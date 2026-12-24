# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Resumable, Zero-PyTorch Publication Experiment Harness for **Looped H-Net Smol** (Round 104).

Executes all 6 scientific studies (8 CLI targets: ``1a``, ``1b``, ``1c``, ``2``, ``3``, ``4``,
``5``, ``6``, or ``all``) cleanly on CPU (``--cpu-smoke``) or NVIDIA Blackwell GPU (``--device cuda``):

  - ``1a``: RQ1 2x2 Factorial Matrix on real ``mixed`` multi-domain corpus (Iso-Param & Iso-FLOP,
            2 seeds, domain evals + Cartesia Part 2 perturbations) -> ``exp1a_factorial.json``
  - ``1b``: RQ1b Canonical ``enwik8`` byte-LM benchmark (90M/5M/5M, dedicated ``enwik8_v4096`` BPE,
            Iso-FLOP + Iso-Wall-Clock) -> ``exp1b_enwik8.json``
  - ``1c``: RQ1c Byte-level algorithmic reasoning (``carry_add``, ``bracket_depth``, ``var_bind``,
            ``char_count``; ID & OOD answer-span BPB + teacher-forced accuracy/exact-match)
            -> ``exp1c_algorithmic.json``
  - ``2`` : RQ2 2-D Router Coupling & Double-Halting Dilemma (7 controlled depth-routing regimes
            including staged Ouro, fixed-prior, and zero-param entropy-coupled)
            -> ``exp2_router_coupling.json``
  - ``3`` : RQ3 All 6 architectural failure-mode & surprise ablations (3a prelude/coda, 3b TBPTT
            gradient severance + per-stage grad norms, 3c dynamic RoPE/NoPE, 3d core LR variance
            scaling, 3e loop injection modes, 3f static chunk capacity pressure)
            -> ``exp3_ablations.json``
  - ``4`` : RQ3f Test-Time Compute Scaling & Perturbation Repair (``r_test in {1,2,3,4,6,8,12}``,
            plus WSD Elastic-Depth ``r=2 -> r=4`` training) -> ``exp4_test_time_scaling.json``
  - ``5`` : RQ4 Mechanistic Interpretability & 2-D Byte-Level Compute Maps on real unseen prose,
            Python/C++ code, multilingual UTF-8, and algorithmic snippets + Exp 3b/3d grad diagnosis
            -> ``exp5_mechanistic.json``
  - ``6`` : RQ5 Blackwell Flat Depth-1 ``IF``+``WHILE`` 2-D Decode Pareto Frontier (with SHA-256
            3-way parity digests) & ``$0.00`` 3B VRAM Matrix -> ``exp6_decode_2d.json``

Hard Invariants:
  - 100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``), zero ``torch``, zero private ``sleek._*`` imports.
  - Pure mathematical Cartesia BPB from ``aux["lm_loss"]`` with ``z_loss_coeff=0.0`` (zero bias).
  - Atomic JSON receipt flushing after every completed run & full ``--resume`` skip support.
  - Model checkpoints stored outside git (default ``/data/agent/sleek/dl/r104_checkpoints/``).
  - Strict VRAM hygiene: ``trainer.close()``, ``del trainer``, ``gc.collect()`` after every run.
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
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import sleek.autograd as ag
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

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
_algo = _load_local("eval_algorithmic")
_diag = _load_local("diagnostics")
_d2 = _load_local("decode_2d")

LoopedHNetConfig = _cfg.LoopedHNetConfig
StageSpec = _cfg.StageSpec
VARIANTS: tuple[str, ...] = _cfg.VARIANTS
get_preset = _cfg.get_preset
build_iso_budget_table = _cfg.build_iso_budget_table

LoopedHNetSmolModel = _mdl.LoopedHNetSmolModel
gather_rope_by_pos = _mdl.gather_rope_by_pos
params_to_cuda = _mdl.params_to_cuda
plan_vram_3b_matrix = _mdl.plan_vram_3b_matrix

DEFAULT_CORPORA_DIR: Path = _dp.DEFAULT_CORPORA_DIR
IGNORE_INDEX: int = _dp.IGNORE_INDEX
LN2: float = _dp.LN2
PERTURBATION_REGIMES: tuple[str, ...] = _dp.PERTURBATION_REGIMES
ByteLevelBPE = _dp.ByteLevelBPE
CorpusSplit = _dp.CorpusSplit
PackedBatch = _dp.PackedBatch
PackedBatchSampler = _dp.PackedBatchSampler
build_cartesia_perturbation_suite = _dp.build_cartesia_perturbation_suite
build_corpus_eval_batches = _dp.build_corpus_eval_batches
build_perturbation_eval_batches = _dp.build_perturbation_eval_batches
compute_bpb = _dp.compute_bpb
extract_enwik8_multilingual_docs = _dp.extract_enwik8_multilingual_docs
load_bpe_tokenizer = _dp.load_bpe_tokenizer
load_corpus_split = _dp.load_corpus_split
pack_documents_to_batches = _dp.pack_documents_to_batches

ALGO_TASKS: tuple[str, ...] = _algo.ALGO_TASKS
build_algorithmic_eval_batches = _algo.build_algorithmic_eval_batches
generate_task_examples = _algo.generate_task_examples
score_answer_span_metrics = _algo.score_answer_span_metrics

compute_stage_grad_norms = _diag.compute_stage_grad_norms
extract_2d_compute_map = _diag.extract_2d_compute_map
format_2d_compute_table = _diag.format_2d_compute_table
grad_norm_ratios = _diag.grad_norm_ratios
pearson_corr = _diag.pearson_corr
router_health_report = _diag.router_health_report
spearman_corr = _diag.spearman_corr
summarize_trajectory_contraction = _diag.summarize_trajectory_contraction

# ---------------------------------------------------------------------------
# Constants & Canonical Receipt Filenames
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR: Path = _THIS_DIR / "results"
DEFAULT_CKPT_DIR: Path = Path("/data/agent/sleek/dl/r104_checkpoints")
DEFAULT_R107_CKPT_DIR: Path = Path("/data/agent/sleek/dl/r107_checkpoints")
ALL_EXPS: tuple[str, ...] = ("1a", "1b", "1c", "2", "3", "4", "5", "6")
V2_EXPS: tuple[str, ...] = ("hw_prof", "2v2", "4v2", "1av2", "1bv2", "1cv2")
VALID_EXPS: tuple[str, ...] = ALL_EXPS + V2_EXPS

RECEIPT_FILES: dict[str, str] = {
    "1a": "exp1a_factorial.json",
    "1b": "exp1b_enwik8.json",
    "1c": "exp1c_algorithmic.json",
    "2": "exp2_router_coupling.json",
    "3": "exp3_ablations.json",
    "4": "exp4_test_time_scaling.json",
    "5": "exp5_mechanistic.json",
    "6": "exp6_decode_2d.json",
}
V2_RECEIPT_FILES: dict[str, str] = {
    "hw_prof": "exp5_hw_profile_rtx5070ti.json",
    "2v2": "exp2_v2_coupling_and_bypass.json",
    "4v2": "exp4_v2_extrapolation.json",
    "1av2": "exp1a_v2_factorial.json",
    "1bv2": "exp1b_v2_enwik8.json",
    "1cv2": "exp1c_v2_algorithmic_ood.json",
}
ALL_RECEIPT_FILES: dict[str, str] = {**RECEIPT_FILES, **V2_RECEIPT_FILES}
MERGED_RECEIPT_FILE: str = "results_rtx5070ti.json"


# ---------------------------------------------------------------------------
# Atomic JSON, Config Serialization, Checkpoint I/O & VRAM Hygiene
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path/non-finite values into strict JSON-safe primitives."""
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
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON receipt (temp file -> fsync -> os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    clean = _json_sanitize(payload)
    encoded = json.dumps(clean, indent=2, sort_keys=False, allow_nan=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_or_init_receipt(path: Path, *, resume: bool, default_doc: dict[str, Any]) -> dict[str, Any]:
    """Load an existing JSON receipt when ``--resume`` is active, else return ``default_doc``."""
    if resume and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return default_doc


def locked_update_receipt(
    path: Path,
    *,
    default_doc: dict[str, Any],
    updater: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Safely merge-and-write a shared JSON receipt across parallel worker processes via flock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            doc = load_or_init_receipt(path, resume=True, default_doc=default_doc)
            updater(doc)
            doc["updated_utc"] = _utc_now()
            atomic_write_json(path, doc)
            return doc
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def config_to_init_dict(cfg: Any) -> dict[str, Any]:
    """Serialize ``LoopedHNetConfig`` into exact constructor kwargs (JSON-safe)."""
    return _json_sanitize(dataclasses.asdict(cfg))


def config_from_init_dict(raw: Mapping[str, Any]) -> Any:
    """Reconstruct an exact ``LoopedHNetConfig`` from ``config_to_init_dict`` output."""
    d = dict(raw)
    d["stages"] = tuple(StageSpec(**st) for st in d.get("stages", ()))
    return LoopedHNetConfig(**d)


def tensor_to_f32_numpy(val: Any) -> np.ndarray:
    """Convert a NumPy array or GPU ``sleek.Tensor`` (FP32/BF16) to contiguous host FP32 NumPy."""
    if isinstance(val, np.ndarray):
        if val.dtype == np.uint16:
            return np.ascontiguousarray(bf16_u16_to_f32(val), dtype=np.float32)
        return np.ascontiguousarray(val, dtype=np.float32)
    arr = np.ascontiguousarray(val.cpu().numpy())
    if str(val.dtype.name) == "bfloat16":
        return np.ascontiguousarray(bf16_u16_to_f32(arr), dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def params_to_f32_numpy(params: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Copy a parameter mapping (CPU or CUDA) to contiguous host FP32 NumPy arrays."""
    return {k: tensor_to_f32_numpy(v) for k, v in params.items()}


def save_params_npz(
    path: Path,
    params: Mapping[str, Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically save parameter-only zero-pickle ``.npz`` checkpoint via ``ag.save_checkpoint``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    clean_meta = _json_sanitize(meta or {})
    ag.save_checkpoint(tmp, dict(params), opt=None, meta=clean_meta)
    os.replace(tmp, path)
    return path


def load_params_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a zero-pickle ``.npz`` checkpoint as CPU FP32 NumPy arrays + metadata dict."""
    with np.load(path, allow_pickle=False) as npz:
        keys = set(npz.files)
        meta_out: dict[str, Any] = {}
        param_dtypes: dict[str, str] = {}
        if "__meta_json__" in keys:
            raw = bytes(np.asarray(npz["__meta_json__"], dtype=np.uint8).tobytes())
            doc = json.loads(raw.decode("utf-8"))
            param_dtypes = dict(doc.get("param_dtypes") or {})
            meta_out = dict(doc.get("meta") or {})
        params: dict[str, np.ndarray] = {}
        for k in sorted(keys):
            if not k.startswith("param."):
                continue
            nm = k[len("param.") :]
            arr = np.asarray(npz[k])
            if param_dtypes.get(nm) == "bfloat16" or arr.dtype == np.uint16:
                params[nm] = np.ascontiguousarray(bf16_u16_to_f32(arr), dtype=np.float32)
            else:
                params[nm] = np.ascontiguousarray(arr, dtype=np.float32)
    return params, meta_out


def transfer_params(
    target_model: Any,
    src_params_f32: Mapping[str, np.ndarray],
    *,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Transfer all shape-matching parameters into ``target_model``; freshly init new keys."""
    merged = target_model.init_params(seed=int(seed))
    transferred: list[str] = []
    fresh: list[str] = []
    for k, target_arr in merged.items():
        if k in src_params_f32 and tuple(src_params_f32[k].shape) == tuple(target_arr.shape):
            merged[k] = np.ascontiguousarray(src_params_f32[k], dtype=np.float32).copy()
            transferred.append(k)
        else:
            fresh.append(k)
    return merged, transferred, fresh


def _cuda_sync_if_needed(device: str) -> None:
    if device == "cuda":
        import sleek

        sleek.cuda.synchronize()


def release_resource(obj: Any, *, device: str) -> None:
    """Strictly close a Trainer/Runner and flush GPU memory & Python garbage."""
    if obj is not None:
        try:
            if hasattr(obj, "close"):
                obj.close()
        finally:
            del obj
    _cuda_sync_if_needed(device)
    gc.collect()


def rebuild_merged_receipt(out_dir: Path, *, target_name: str, device: str, scale: str) -> Path:
    """Merge all present per-experiment JSON receipts into ``results_rtx5070ti.json``."""
    experiments: dict[str, Any] = {}
    included: list[str] = []
    for exp_key in ALL_EXPS:
        fpath = out_dir / RECEIPT_FILES[exp_key]
        if fpath.exists():
            experiments[exp_key] = json.loads(fpath.read_text(encoding="utf-8"))
            included.append(exp_key)
    merged = {
        "schema_version": 1,
        "updated_utc": _utc_now(),
        "target_name": target_name,
        "device": device,
        "scale": scale,
        "experiments_included": included,
        "experiments": experiments,
    }
    merged_path = out_dir / MERGED_RECEIPT_FILE
    atomic_write_json(merged_path, merged)
    return merged_path


# ---------------------------------------------------------------------------
# Zero-Backward ForwardEvalRunner (CPU & Single-CUDAGraph GPU)
# ---------------------------------------------------------------------------


def _sleek_dtype_by_name(dt_name: str) -> Any:
    import sleek

    mapping = {
        "float32": sleek.float32,
        "bfloat16": sleek.bfloat16,
        "float16": sleek.float16,
        "int32": sleek.int32,
        "int64": sleek.int64,
        "uint8": sleek.uint8,
        "uint16": sleek.uint16,
    }
    if dt_name not in mapping:
        raise ValueError(f"Unsupported Sleek dtype name {dt_name!r}")
    return mapping[dt_name]


def _make_forward_with_h_final_loss_fn(
    model: Any,
    *,
    batch_size: int,
    dtype: str,
    ignore_index: int = IGNORE_INDEX,
    use_embedding_segments: bool = False,
) -> Callable[..., tuple[ag.Var, dict[str, ag.Var]]]:
    """Build a forward loss_fn identical to ``model.make_loss_fn`` that also exposes ``h_final``."""
    c = model.cfg
    b_dim = int(batch_size)
    l_dim = int(c.seq_len)
    ign = int(ignore_index)
    param_keys = tuple(model.param_specs(dtype=dtype).keys())
    has_rope = c.any_uses_rope()

    def loss_fn(**kwargs: ag.Var) -> tuple[ag.Var, dict[str, ag.Var]]:
        params = {k: kwargs[k] for k in param_keys}
        aux: dict[str, ag.Var] = {}
        rope_cos = kwargs["rope_cos"] if has_rope else None
        rope_sin = kwargs["rope_sin"] if has_rope else None
        emb_off = kwargs["embed_offsets"] if use_embedding_segments else None
        emb_pos = kwargs["embed_pos"] if use_embedding_segments else None

        if c.is_hierarchical:
            d0 = int(c.stages[0].d_model)
            emb = ag.embedding(params["byte_embed"], kwargs["input_ids"], offsets=emb_off, pos=emb_pos)
            x0 = ag.reshape(emb, (b_dim, l_dim, d0))
            ratio_losses: list[ag.Var] = []
            mor_box: list[ag.Var] = []
            h_out = model._forward_stage_var(
                0,
                x0,
                kwargs["doc_id"],
                params,
                rope_cos,
                rope_sin,
                ratio_losses,
                aux,
                mor_box,
            )
            h_final = ag.rms_norm(ag.reshape(h_out, (b_dim * l_dim, d0)), params["final_norm"], eps=c.rms_norm_eps)
            lm_w = params["byte_embed"] if c.tie_word_embeddings else params["lm_head"]
            lm_loss = ag.linear_cross_entropy(
                h_final, lm_w, kwargs["target_ids"], ignore_index=ign, z_loss=float(c.z_loss_coeff)
            )
            ratio_loss = ratio_losses[0]
            for rl in ratio_losses[1:]:
                ratio_loss = ag.add(ratio_loss, rl)
            mor_loss = mor_box[0]
            total_loss = ag.add(lm_loss, ratio_loss)
            if c.has_ouro_gate and c.loop_depth >= 2 and c.mor_loss_weight > 0.0:
                total_loss = ag.add(total_loss, mor_loss)
        else:
            d = int(c.hidden_size)
            emb = ag.embedding(params["embed_weight"], kwargs["input_ids"], offsets=emb_off, pos=emb_pos)
            x0 = ag.reshape(emb, (b_dim, l_dim, d))
            if has_rope and c.pos_mode == "byte_offset_3_1":
                assert rope_cos is not None and rope_sin is not None
                cos_c, sin_c = gather_rope_by_pos(rope_cos, rope_sin, kwargs["pos_ids"])
            else:
                cos_c, sin_c = rope_cos, rope_sin
            h_core, mor_loss = model._run_main_core_var(
                x0,
                params=params,
                doc_id=kwargs.get("doc_id"),
                rope_cos=cos_c,
                rope_sin=sin_c,
                chunk_starts=None,
                chunk_ends=None,
                p_chunk=None,
                target_ratio=1.0,
                aux=aux,
            )
            h_final = ag.rms_norm(ag.reshape(h_core, (b_dim * l_dim, d)), params["final_norm"], eps=c.rms_norm_eps)
            lm_w = params["embed_weight"] if c.tie_word_embeddings else params["lm_head_weight"]
            lm_loss = ag.linear_cross_entropy(
                h_final, lm_w, kwargs["target_ids"], ignore_index=ign, z_loss=float(c.z_loss_coeff)
            )
            ratio_loss = ag.scale(ag.stop_gradient(lm_loss), 0.0)
            total_loss = (
                ag.add(lm_loss, mor_loss)
                if (c.has_ouro_gate and c.loop_depth >= 2 and c.mor_loss_weight > 0.0)
                else lm_loss
            )

        ordered_aux: dict[str, ag.Var] = {
            "lm_loss": ag.stop_gradient(lm_loss),
            "ratio_loss": ag.stop_gradient(ratio_loss),
            "mor_loss": ag.stop_gradient(mor_loss),
            "h_final": ag.stop_gradient(h_final),
        }
        ordered_aux.update(aux)
        return total_loss, ordered_aux

    return loss_fn


class ForwardEvalRunner:
    """Zero-backward, zero-optimizer forward-only evaluator (CPU NumPy or GPU single-CUDAGraph).

    Avoids allocating backward slabs, gradient buffers, or AdamW states during test-time depth
    extrapolation (e.g., ``r_test=12``), mechanistic probes (Exp 5), and Exp 1c logits scoring.
    """

    def __init__(
        self,
        model: Any,
        params_f32: Mapping[str, np.ndarray],
        *,
        batch_size: int,
        device: str = "cpu",
        dtype: str | None = None,
        return_h_final: bool = False,
    ) -> None:
        self.model = model
        self.device = str(device)
        self.is_gpu = self.device == "cuda"
        self.batch_size = int(batch_size)
        self.dtype = model.cfg.dtype if dtype is None else str(dtype)
        self.use_embedding_segments = self.is_gpu
        self.return_h_final = bool(return_h_final)

        p_specs = model.param_specs(dtype=self.dtype)
        b_specs = model.batch_specs(batch_size=self.batch_size, use_embedding_segments=self.use_embedding_segments)
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())

        if self.return_h_final:
            loss_fn = _make_forward_with_h_final_loss_fn(
                model,
                batch_size=self.batch_size,
                dtype=self.dtype,
                use_embedding_segments=self.use_embedding_segments,
            )
        else:
            loss_fn = model.make_loss_fn(
                batch_size=self.batch_size,
                dtype=self.dtype,
                use_embedding_segments=self.use_embedding_segments,
                return_aux=True,
            )

        def _pos_fn(*args: ag.Var) -> ag.Var | tuple[ag.Var, dict[str, ag.Var]]:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        self.step = ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=(),
            name=f"fwd_eval_{model.cfg.name}",
            optimize=True,
        )
        self.b_specs = b_specs
        self.p_specs = p_specs
        self.runner: Any = None
        self.batch_slots: dict[str, Any] = {}
        self.gpu_params: dict[str, Any] = {}
        self.cpu_params: dict[str, np.ndarray] = {}

        if self.is_gpu:
            import sleek

            self.gpu_params = params_to_cuda(params_f32, p_specs, dtype=self.dtype)
            for bk, (sh, dt_name) in b_specs.items():
                self.batch_slots[bk] = sleek.zeros(*sh, dtype=_sleek_dtype_by_name(dt_name), device="cuda")
            persistent: dict[str, Any] = {**self.gpu_params, **self.batch_slots}
            self.runner = self.step.compile_gpu(persistent, device="cuda")
            self._captured = False
        else:
            self.cpu_params = {k: np.ascontiguousarray(params_f32[k], dtype=np.float32) for k in p_specs}

    def load_params(self, params_f32: Mapping[str, np.ndarray]) -> None:
        """Overwrite model parameters in-place without rebuilding or recapturing the eval graph."""
        if self.is_gpu:
            import sleek

            for k, (_sh, k_dt) in self.p_specs.items():
                arr_f32 = np.ascontiguousarray(params_f32[k], dtype=np.float32)
                if k_dt == "bfloat16":
                    host = sleek.from_numpy(f32_to_bf16_u16(arr_f32)).view(sleek.bfloat16).reshape(arr_f32.shape)
                else:
                    host = sleek.from_numpy(arr_f32)
                self.gpu_params[k].copy_(host)
            sleek.cuda.synchronize()
        else:
            for k in self.p_specs:
                self.cpu_params[k][...] = np.ascontiguousarray(params_f32[k], dtype=np.float32)

    def eval_step(self, batch_np: Mapping[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        if self.is_gpu:
            import sleek

            assert self.runner is not None
            for bk in self.b_specs:
                host = sleek.from_numpy(np.ascontiguousarray(batch_np[bk]))
                self.batch_slots[bk].copy_(host)
            if not self._captured:
                self.runner.capture_eval_step(warmup=1)
                self._captured = True
            self.runner.eval_step()
            return float(self.runner.loss()), self.runner.aux_numpy()

        loss_val, aux = self.step.run_forward_numpy({**self.cpu_params, **batch_np}, return_aux=True)
        return float(loss_val), {k: v.copy() for k, v in aux.items()}

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        self.batch_slots.clear()
        self.gpu_params.clear()
        self.cpu_params.clear()


# ---------------------------------------------------------------------------
# Experiment Configuration & Corpus Bundle Management
# ---------------------------------------------------------------------------


def make_experiment_config(
    variant: str,
    *,
    scale: str,
    budget: str,
    cpu_smoke: bool,
    steps: int,
    **overrides: Any,
) -> Any:
    """Build a controlled Round 104 config with pure NLL (``z_loss_coeff=0.0``) & WSD defaults."""
    eff_scale = "tiny_ci" if cpu_smoke else scale
    cfg = get_preset(variant, eff_scale, budget=budget)
    if cpu_smoke:
        base_ov: dict[str, Any] = {
            "batch_size": 2,
            "micro_steps": 1,
            "dtype": "float32",
            "optimizer_mode": "adamw",
            "lr_schedule": "wsd",
            "warmup_steps": min(1, max(0, int(steps) - 1)),
            "total_steps": max(1, int(steps)),
            "wsd_decay_fraction": 0.25,
            "wsd_decay_style": "1-sqrt",
            "z_loss_coeff": 0.0,
        }
    else:
        bs = 8 if eff_scale == "rtx_20m" else cfg.batch_size
        base_ov = {
            "batch_size": bs,
            "micro_steps": 1,
            "dtype": "bfloat16",
            "optimizer_mode": "adamw",
            "lr_schedule": "wsd",
            "peak_lr": 1e-3,
            "min_lr": 1e-4,
            "warmup_steps": min(100, max(1, int(steps) // 10)),
            "total_steps": max(1, int(steps)),
            "wsd_decay_fraction": 0.15,
            "wsd_decay_style": "1-sqrt",
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "z_loss_coeff": 0.0,
        }
    base_ov.update(overrides)
    return cfg.with_overrides(**base_ov)


def _snapshot_schedule(total_steps: int, *, cpu_smoke: bool) -> tuple[int, ...]:
    if cpu_smoke:
        pts = sorted({0, max(1, total_steps // 2), total_steps})
        return tuple(pts)
    grid = [0, 250, 500, 1000, 1500, 2000, 2500, 3000]
    pts = sorted({s for s in grid if s <= total_steps} | {total_steps})
    return tuple(pts)


def _grad_norm_schedule(total_steps: int, *, cpu_smoke: bool) -> tuple[int, ...]:
    if cpu_smoke:
        return tuple(sorted({0, max(0, total_steps - 1)}))
    base = (50, 300, 600, total_steps - 1)
    return tuple(sorted({s for s in base if 0 <= s < total_steps}))


def _stage_m_cap_override(cfg: Any, frac: float, *, cpu_smoke: bool) -> Any:
    """Apply RQ3f static chunk capacity fraction ``M_cap / L`` (e.g. 0.50, 0.25, 0.16, 0.10)."""
    st0 = cfg.stages[0]
    raw = float(frac) * float(cfg.seq_len)
    if cpu_smoke:
        cap = max(3, min(int(cfg.seq_len), round(raw)))
    else:
        cap = max(16, min(int(cfg.seq_len), round(raw / 16.0) * 16))
    new_st0 = replace(st0, max_chunks=cap)
    headroom = float(cap) / (float(cfg.seq_len) / float(st0.target_ratio))
    return cfg.with_overrides(stages=(new_st0, *cfg.stages[1:]), m_cap_ratio=headroom)


def _stage_ratio_loss_override(cfg: Any, weight: float) -> Any:
    """Override stage-0 H-Net ratio-loss weight cleanly."""
    if not cfg.stages:
        return cfg
    st0 = replace(cfg.stages[0], ratio_loss_weight=float(weight))
    return cfg.with_overrides(stages=(st0, *cfg.stages[1:]))


class BatchPrefetcher:
    """Single-thread background CPU prefetcher overlapping batch prep with GPU step execution."""

    def __init__(
        self,
        sampler: Any,
        model: Any,
        *,
        total_steps: int,
        use_embedding_segments: bool,
        jitter_rng: np.random.Generator | None = None,
        maxsize: int = 8,
    ) -> None:
        self._sampler = sampler
        self._model = model
        self._total = int(total_steps)
        self._use_emb = bool(use_embedding_segments)
        self._jitter_rng = jitter_rng
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(2, int(maxsize)))
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, name="lhns_prefetch", daemon=True)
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
                    jitter_rng=self._jitter_rng,
                )
                while not self._stop.is_set():
                    try:
                        self._q.put((packed, batch_np), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - surfaced to main thread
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
            raise StopIteration("BatchPrefetcher exhausted unexpectedly")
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


class CorpusBundle:
    """Lazy, cached corpus, BPE tokenizer, paired eval batch & perturbation suite manager."""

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
    ) -> None:
        self.corpora_dir = Path(corpora_dir)
        self.scale = str(scale)
        self.cpu_smoke = bool(cpu_smoke)
        self.batch_size = int(batch_size)
        self.seq_len_byte = int(seq_len_byte)
        self.seq_len_bpe = int(seq_len_bpe)
        self.eval_batches = int(eval_batches)
        self.max_eval_bytes = (
            min(512, self.eval_batches * self.batch_size * self.seq_len_byte)
            if self.cpu_smoke
            else self.eval_batches * self.batch_size * self.seq_len_byte
        )
        self._splits: dict[tuple[str, str], Any] = {}
        self._bpes: dict[str, Any] = {}
        self._paired_evals: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._pert_suite: dict[str, Any] | None = None
        self._pert_evals: dict[str, dict[str, Any]] | None = None
        self._algo_evals: dict[int, dict[str, Any]] = {}

    def get_bpe(self, key: str = "mixed") -> Any:
        if key in self._bpes:
            return self._bpes[key]
        if self.cpu_smoke:
            tiny = load_corpus_split("tiny_ci", "train")
            docs = [tiny.get_doc_bytes(i) for i in range(tiny.num_docs)]
            tok = ByteLevelBPE.train(docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
            self._bpes[key] = tok
            return tok
        if key == "enwik8":
            tok_name = "enwik8_v4096"
        elif self.scale == "b200_60m":
            tok_name = "mixed_v8192"
        else:
            tok_name = "mixed_v4096"
        tok = load_bpe_tokenizer(tok_name, corpora_dir=self.corpora_dir)
        self._bpes[key] = tok
        return tok

    def get_split(self, corpus: str, split: str) -> Any:
        cache_key = (corpus, split)
        if cache_key in self._splits:
            return self._splits[cache_key]
        if corpus == "algorithmic":
            n_b = 20_000 if self.cpu_smoke else 2_000_000
            sp = load_corpus_split("algorithmic", split, algo_bytes=n_b, algo_seed=104)
        elif self.cpu_smoke:
            sp = load_corpus_split("tiny_ci", split)
        else:
            sp = load_corpus_split(corpus, split, corpora_dir=self.corpora_dir)
        self._splits[cache_key] = sp
        return sp

    def get_paired_eval(self, corpus: str, split: str, *, bpe_key: str = "mixed") -> dict[str, Any]:
        key = (corpus, split, bpe_key)
        if key in self._paired_evals:
            return self._paired_evals[key]
        sp = self.get_split(corpus, split)
        bpe = self.get_bpe(bpe_key)
        paired = build_corpus_eval_batches(
            sp,
            bpe=bpe,
            batch_size=self.batch_size,
            seq_len_byte=self.seq_len_byte,
            seq_len_bpe=self.seq_len_bpe,
            max_eval_bytes=self.max_eval_bytes,
        )
        self._paired_evals[key] = paired
        return paired

    def get_perturbation_suite_and_batches(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        if self._pert_suite is not None and self._pert_evals is not None:
            return self._pert_suite, self._pert_evals
        bpe = self.get_bpe("mixed")
        if self.cpu_smoke:
            tiny = load_corpus_split("tiny_ci", "val")
            d0 = tiny.get_doc_bytes(0)[:120].decode("utf-8", errors="ignore").encode("utf-8")
            d2 = tiny.get_doc_bytes(min(2, tiny.num_docs - 1))[:120].decode("utf-8", errors="ignore").encode("utf-8")
            suite = build_cartesia_perturbation_suite(
                bpe=bpe,
                target_bytes_per_regime=128,
                seed=104,
                clean_docs_override=[d0],
                multilingual_docs_override=[d2],
            )
        else:
            suite = build_cartesia_perturbation_suite(
                corpora_dir=self.corpora_dir,
                bpe=bpe,
                target_bytes_per_regime=65_536,
                seed=104,
            )
        evals = build_perturbation_eval_batches(
            suite,
            bpe=bpe,
            batch_size=self.batch_size,
            seq_len_byte=self.seq_len_byte,
            seq_len_bpe=self.seq_len_bpe,
        )
        self._pert_suite = suite
        self._pert_evals = evals
        return suite, evals

    def get_algorithmic_eval_suite(self, n_examples_per_task: int | None = None) -> dict[str, Any]:
        n_ex = (8 if self.cpu_smoke else 128) if n_examples_per_task is None else int(n_examples_per_task)
        if n_ex in self._algo_evals:
            return self._algo_evals[n_ex]
        bpe = self.get_bpe("mixed")
        suite = build_algorithmic_eval_batches(
            bpe=bpe,
            batch_size=self.batch_size,
            seq_len_byte=self.seq_len_byte,
            seq_len_bpe=self.seq_len_bpe,
            n_examples_per_task=n_ex,
            seed=104,
        )
        self._algo_evals[n_ex] = suite
        return suite

    def get_eval_batches_for_cfg(self, paired: Mapping[str, Any], cfg: Any) -> list[Any]:
        batches = list(paired["byte_batches"] if cfg.is_byte_level else paired["bpe_batches"])
        if self.cpu_smoke:
            return batches[: max(1, self.eval_batches)]
        return batches


# ---------------------------------------------------------------------------
# Pure Cartesia BPB & Mechanistic Batch Evaluators
# ---------------------------------------------------------------------------


def evaluate_batches_bpb(
    eval_fn: Callable[[dict[str, np.ndarray]], tuple[float, dict[str, np.ndarray]]],
    model: Any,
    packed_batches: Sequence[Any],
    *,
    use_embedding_segments: bool,
    answer_only: bool = False,
    collect_coupling: bool = False,
) -> dict[str, Any]:
    """Evaluate exact Cartesia normalized BPB + router/depth health over ``packed_batches``."""
    cfg = model.cfg
    target_ratios = [float(st.target_ratio) for st in cfg.stages] if cfg.stages else None

    total_nll = 0.0
    total_valid_tok = 0
    total_raw_bytes = 0
    ratio_losses: list[float] = []
    mor_losses: list[float] = []
    step_deltas_acc: list[np.ndarray] = []

    # Router & depth aggregates across all evaluated batches
    s0_f_vals: list[float] = []
    s0_g_vals: list[float] = []
    s0_ovf_vals: list[float] = []
    s0_cnt_vals: list[float] = []
    s0_emp_comp_vals: list[float] = []
    s0_m_cap: int | None = None

    s1_f_vals: list[float] = []
    s1_ovf_vals: list[float] = []
    s1_emp_comp_vals: list[float] = []

    exit_prob_rows: list[np.ndarray] = []
    all_chunk_lens: list[float] = []
    all_chunk_depths: list[float] = []
    all_chunk_probs: list[float] = []

    batches_scored = 0

    for pb in packed_batches:
        if answer_only:
            if pb.answer_mask is None or int(pb.n_answer_tokens) <= 0 or int(pb.n_answer_bytes) <= 0:
                continue
            n_tok = int(pb.n_answer_tokens)
            n_bytes = int(pb.n_answer_bytes)
            masked_tgt = np.where(pb.answer_mask, pb.targets, int(pb.ignore_index)).astype(np.int32)
            pb_eff = replace(pb, targets=masked_tgt)
        else:
            if int(pb.n_valid_tokens) <= 0 or int(pb.n_raw_bytes) <= 0:
                continue
            n_tok = int(pb.n_valid_tokens)
            n_bytes = int(pb.n_raw_bytes)
            pb_eff = pb

        batch_np = model.prepare_batch_numpy(pb_eff, use_embedding_segments=use_embedding_segments)
        _tot_loss, aux = eval_fn(batch_np)
        lm_loss = float(np.asarray(aux["lm_loss"], dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(lm_loss):
            continue

        total_nll += lm_loss * float(n_tok)
        total_valid_tok += n_tok
        total_raw_bytes += n_bytes
        batches_scored += 1

        if "ratio_loss" in aux:
            ratio_losses.append(float(np.asarray(aux["ratio_loss"], dtype=np.float64).reshape(-1)[0]))
        if "mor_loss" in aux:
            mor_losses.append(float(np.asarray(aux["mor_loss"], dtype=np.float64).reshape(-1)[0]))
        if "step_deltas" in aux:
            step_deltas_acc.append(np.asarray(aux["step_deltas"], dtype=np.float64).reshape(-1))

        health = router_health_report(aux, target_ratios=target_ratios)
        if "s0" in health["stages"]:
            st0 = health["stages"]["s0"]
            s0_f_vals.append(float(st0["boundary_rate_F"]))
            s0_g_vals.append(float(st0["mean_p_eff"]))
            s0_ovf_vals.append(float(st0["overflow_rate"]))
            s0_cnt_vals.append(float(st0["mean_chunk_count"]))
            s0_emp_comp_vals.append(float(st0["empirical_compression"]))
            s0_m_cap = int(st0["m_cap"])
        if "s1" in health["stages"]:
            st1 = health["stages"]["s1"]
            s1_f_vals.append(float(st1["boundary_rate_F"]))
            s1_ovf_vals.append(float(st1["overflow_rate"]))
            s1_emp_comp_vals.append(float(st1["empirical_compression"]))

        if "exit_probs" in aux:
            ep = np.asarray(aux["exit_probs"], dtype=np.float64)
            r_dim = int(ep.shape[-1])
            flat = ep.reshape(-1, r_dim)
            doc_key = None
            for cand in ("s1_chunk_doc_id", "s0_chunk_doc_id"):
                if cand in aux and np.asarray(aux[cand]).size == flat.shape[0]:
                    doc_key = cand
                    break
            if doc_key is not None:
                valid = np.asarray(aux[doc_key]).reshape(-1) >= 0
                if np.any(valid):
                    flat = flat[valid]
            if flat.shape[0] > 0:
                exit_prob_rows.append(flat)

        if collect_coupling and cfg.is_hierarchical:
            b_rows = int(pb.input_ids.shape[0])
            for bi in range(b_rows):
                raw_row = pb.input_ids[bi].astype(np.uint8).tobytes()
                cmap = extract_2d_compute_map(raw_row, aux, batch_idx=bi, max_bytes=len(raw_row))
                for ch in cmap["chunks"]:
                    all_chunk_lens.append(float(ch["length"]))
                    all_chunk_depths.append(float(ch["expected_depth"]))
                    all_chunk_probs.append(float(ch["boundary_prob"]))

    if total_valid_tok <= 0 or total_raw_bytes <= 0:
        return {
            "bpb": None,
            "mean_nll_nats": None,
            "n_valid_tokens": 0,
            "n_raw_bytes": 0,
            "batches_scored": 0,
        }

    mean_nll = total_nll / float(total_valid_tok)
    bpb = compute_bpb(mean_nll, n_valid_tokens=total_valid_tok, n_raw_bytes=total_raw_bytes)
    out: dict[str, Any] = {
        "bpb": float(bpb),
        "mean_nll_nats": float(mean_nll),
        "n_valid_tokens": int(total_valid_tok),
        "n_raw_bytes": int(total_raw_bytes),
        "batches_scored": int(batches_scored),
        "ratio_loss": float(np.mean(ratio_losses)) if ratio_losses else 0.0,
        "mor_loss": float(np.mean(mor_losses)) if mor_losses else 0.0,
    }

    if s0_f_vals:
        out["s0_router"] = {
            "boundary_rate_F": float(np.mean(s0_f_vals)),
            "mean_p_eff_G": float(np.mean(s0_g_vals)),
            "overflow_rate": float(np.mean(s0_ovf_vals)),
            "mean_chunk_count": float(np.mean(s0_cnt_vals)),
            "empirical_compression": float(np.mean(s0_emp_comp_vals)),
            "m_cap": s0_m_cap,
        }
    if s1_f_vals:
        out["s1_router"] = {
            "boundary_rate_F": float(np.mean(s1_f_vals)),
            "overflow_rate": float(np.mean(s1_ovf_vals)),
            "empirical_compression": float(np.mean(s1_emp_comp_vals)),
        }

    if exit_prob_rows:
        ep_all = np.concatenate(exit_prob_rows, axis=0)
        r_dim = int(ep_all.shape[-1])
        steps_arr = np.arange(1, r_dim + 1, dtype=np.float64)
        exp_depths = ep_all @ steps_arr
        mean_probs = np.mean(ep_all, axis=0)
        p_safe = np.clip(ep_all, 1e-12, 1.0)
        mean_ent = float(np.mean(-np.sum(p_safe * np.log(p_safe), axis=-1)))
        max_ent = math.log(float(max(1, r_dim)))
        out["depth"] = {
            "loop_depth": r_dim,
            "mean_expected_depth": float(np.mean(exp_depths)),
            "depth_std": float(np.std(exp_depths)),
            "mean_exit_probs": [float(v) for v in mean_probs],
            "mean_entropy_nats": mean_ent,
            "normalized_entropy": (mean_ent / max_ent) if max_ent > 0.0 else 0.0,
            "exit_collapsed": bool(r_dim >= 2 and float(np.max(mean_probs)) > 0.98),
        }

    if step_deltas_acc:
        mean_deltas = np.mean(np.stack(step_deltas_acc, axis=0), axis=0)
        out["contraction"] = summarize_trajectory_contraction(mean_deltas)

    if collect_coupling:
        out["coupling"] = {
            "num_chunks": len(all_chunk_lens),
            "mean_chunk_len": float(np.mean(all_chunk_lens)) if all_chunk_lens else 0.0,
            "mean_expected_depth": float(np.mean(all_chunk_depths)) if all_chunk_depths else 0.0,
            "pearson_len_depth": pearson_corr(all_chunk_lens, all_chunk_depths),
            "spearman_len_depth": spearman_corr(all_chunk_lens, all_chunk_depths),
            "pearson_prob_depth": pearson_corr(all_chunk_probs, all_chunk_depths),
            "spearman_prob_depth": spearman_corr(all_chunk_probs, all_chunk_depths),
        }

    return out


def evaluate_algorithmic_model(
    model: Any,
    params_f32: Mapping[str, np.ndarray],
    algo_suite: Mapping[str, Any],
    *,
    device: str,
    dtype: str,
    batch_size: int,
    eval_runner: ForwardEvalRunner | None = None,
) -> dict[str, Any]:
    """Evaluate ID & OOD answer-span BPB + teacher-forced exact-match & token accuracy."""
    cfg = model.cfg
    if cfg.is_hierarchical:
        lm_key = "byte_embed" if cfg.tie_word_embeddings else "lm_head"
    else:
        lm_key = "embed_weight" if cfg.tie_word_embeddings else "lm_head_weight"
    lm_w_f32 = np.ascontiguousarray(params_f32[lm_key], dtype=np.float32)  # [V, d_out]

    owns_runner = eval_runner is None
    if eval_runner is None:
        runner = ForwardEvalRunner(
            model,
            params_f32,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            return_h_final=True,
        )
    else:
        runner = eval_runner
        runner.load_params(params_f32)
    use_emb_seg = device == "cuda"
    results: dict[str, Any] = {"splits": {}}
    try:
        for split_name in ("id", "ood"):
            sp_entry = algo_suite["splits"][split_name]
            split_out: dict[str, Any] = {"per_task": {}, "all": {}}

            def _score_batch_list(batches: Sequence[Any]) -> dict[str, Any]:
                tot_nll = 0.0
                tot_ans_tok = 0
                tot_ans_bytes = 0
                tot_correct_tok = 0.0
                tot_exact_docs = 0.0
                tot_docs = 0
                deltas_list: list[np.ndarray] = []

                for pb in batches:
                    if pb.answer_mask is None or int(pb.n_answer_tokens) <= 0 or int(pb.n_answer_bytes) <= 0:
                        continue
                    masked_tgt = np.where(pb.answer_mask, pb.targets, int(pb.ignore_index)).astype(np.int32)
                    pb_masked = replace(pb, targets=masked_tgt)
                    batch_np = model.prepare_batch_numpy(pb_masked, use_embedding_segments=use_emb_seg)
                    _loss_val, aux = runner.eval_step(batch_np)
                    h_final = np.asarray(aux["h_final"], dtype=np.float32)  # [B*L, d_out]
                    b_sz, s_len = pb.input_ids.shape
                    logits = (h_final @ lm_w_f32.T).reshape(b_sz, s_len, int(cfg.vocab_size))
                    m = score_answer_span_metrics(logits, pb)
                    if m["n_answer_tokens"] <= 0 or m["n_answer_bytes"] <= 0:
                        continue
                    tot_nll += float(m["answer_nll_nats"]) * float(m["n_answer_tokens"])
                    tot_ans_tok += int(m["n_answer_tokens"])
                    tot_ans_bytes += int(m["n_answer_bytes"])
                    tot_correct_tok += float(m["teacher_forced_token_acc"]) * float(m["n_answer_tokens"])
                    tot_exact_docs += float(m["teacher_forced_exact_match"]) * float(m["n_docs_scored"])
                    tot_docs += int(m["n_docs_scored"])
                    if "step_deltas" in aux:
                        deltas_list.append(np.asarray(aux["step_deltas"], dtype=np.float64).reshape(-1))

                if tot_ans_tok <= 0 or tot_ans_bytes <= 0:
                    return {
                        "answer_bpb": None,
                        "answer_nll_nats": None,
                        "teacher_forced_token_acc": 0.0,
                        "teacher_forced_exact_match": 0.0,
                        "n_answer_tokens": 0,
                        "n_answer_bytes": 0,
                        "n_docs_scored": 0,
                    }
                res_d: dict[str, Any] = {
                    "answer_bpb": float(tot_nll / (float(tot_ans_bytes) * LN2)),
                    "answer_nll_nats": float(tot_nll / float(tot_ans_tok)),
                    "teacher_forced_token_acc": float(tot_correct_tok / float(tot_ans_tok)),
                    "teacher_forced_exact_match": float(tot_exact_docs / float(max(1, tot_docs))),
                    "n_answer_tokens": int(tot_ans_tok),
                    "n_answer_bytes": int(tot_ans_bytes),
                    "n_docs_scored": int(tot_docs),
                }
                if deltas_list:
                    res_d["contraction"] = summarize_trajectory_contraction(
                        np.mean(np.stack(deltas_list, axis=0), axis=0)
                    )
                return res_d

            key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
            for task in ALGO_TASKS:
                split_out["per_task"][task] = _score_batch_list(sp_entry["per_task"][task][key])
            split_out["all"] = _score_batch_list(sp_entry["all"][key])
            results["splits"][split_name] = split_out
    finally:
        if owns_runner:
            release_resource(runner, device=device)

    return results


# ---------------------------------------------------------------------------
# Unified Controlled Training Runner
# ---------------------------------------------------------------------------


def _extract_trainer_grads_f32(
    trainer: Any,
    batch_np: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Extract exact pre-clip FP32 parameter gradients on GPU or CPU."""
    if trainer.is_gpu:
        assert trainer.runner is not None
        _cuda_sync_if_needed("cuda")
        return {k: tensor_to_f32_numpy(v) for k, v in trainer.runner.grads().items()}
    inputs = {**trainer.params, **trainer.static_inputs, **batch_np}
    if trainer.compiled.aux_names:
        _loss, grads, _aux = trainer.compiled.run_numpy(inputs, return_aux=True)
    else:
        _loss, grads = trainer.compiled.run_numpy(inputs)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in grads.items()}


def run_training_job(
    *,
    run_id: str,
    experiment: str,
    cfg: Any,
    budget: str,
    seed: int,
    train_corpus: Any,
    bpe: Any | None,
    primary_val_batches: Sequence[Any],
    extra_eval_sets: Mapping[str, Sequence[Any]],
    device: str,
    cpu_smoke: bool,
    steps: int | None = None,
    init_params_f32: Mapping[str, np.ndarray] | None = None,
    grad_norm_steps: Sequence[int] = (),
    collect_coupling_on_primary: bool = False,
    save_ckpt_path: Path | None = None,
    ckpt_extra_meta: Mapping[str, Any] | None = None,
    return_final_params: bool = False,
    reuse_trainer: Any | None = None,
    keep_trainer_open: bool = False,
    out_trainer_box: list[Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Execute one controlled training run with strict teardown & complete telemetry."""
    n_steps = int(cfg.total_steps if steps is None else steps)
    eff_dt = cfg.dtype
    use_emb_seg = device == "cuda"
    model = LoopedHNetSmolModel(cfg)
    flops_info = cfg.flops_per_byte()
    flops_per_byte_total = float(flops_info["total"])

    run_t0 = time.perf_counter()
    if reuse_trainer is not None:
        trainer = reuse_trainer
        p_reset = (
            {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in init_params_f32.items()}
            if init_params_f32 is not None
            else model.init_params(seed=int(seed))
        )
        trainer.reset_weights(p_reset, reset_optimizer=True, lr=float(cfg.peak_lr))
    else:
        if init_params_f32 is not None:
            if device == "cuda":
                p_init: dict[str, Any] = params_to_cuda(init_params_f32, model.param_specs(dtype=eff_dt), dtype=eff_dt)
            else:
                p_init = {k: np.ascontiguousarray(v, dtype=np.float32).copy() for k, v in init_params_f32.items()}
        else:
            p_init = None

        trainer = model.make_trainer(
            params=p_init,
            batch_size=int(cfg.batch_size),
            device=device,
            dtype=eff_dt,
            use_embedding_segments=use_emb_seg,
            return_aux=True,
            micro_steps=1,
            master_weights=True,
            seed=int(seed),
            name=run_id,
        )
    if out_trainer_box is not None:
        out_trainer_box.append(trainer)

    final_params_f32: dict[str, np.ndarray] | None = None
    try:
        tr_summary = trainer.summary()
        vram_mib = float(tr_summary["total_accounted_bytes"]) / float(1 << 20)
        slab_peak_mib = float(tr_summary["slab_peak_bytes"]) / float(1 << 20)
        graph_nodes = tr_summary.get("graph_nodes")

        sampler = PackedBatchSampler(
            train_corpus,
            batch_size=int(cfg.batch_size),
            seq_len=int(cfg.seq_len),
            bpe=(None if cfg.is_byte_level else bpe),
            seed=104 + int(seed) * 1009,
            shuffle_docs=True,
        )

        snap_set = set(_snapshot_schedule(n_steps, cpu_smoke=cpu_smoke))
        grad_set = {int(s) for s in grad_norm_steps}
        learning_curve: list[dict[str, Any]] = []
        grad_norm_snapshots: list[dict[str, Any]] = []

        def _eval_fn(b_np: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
            res = trainer.eval_step(b_np, return_aux=True)
            assert isinstance(res, tuple)
            return float(res[0]), res[1]

        # Step 0 snapshot (fresh init or transferred weights before any gradient step)
        if 0 in snap_set and primary_val_batches:
            ev0 = evaluate_batches_bpb(
                _eval_fn, model, primary_val_batches, use_embedding_segments=use_emb_seg
            )
            s0_r = ev0.get("s0_router", {})
            learning_curve.append(
                {
                    "step": 0,
                    "bytes_seen": 0,
                    "flops_seen": 0.0,
                    "wall_s": 0.0,
                    "train_lm_bpb": None,
                    "val_bpb": ev0["bpb"],
                    "ratio_loss": ev0["ratio_loss"],
                    "mor_loss": ev0["mor_loss"],
                    "f_s0": s0_r.get("boundary_rate_F"),
                    "overflow_rate": s0_r.get("overflow_rate", 0.0),
                    "lr": float(model.make_lr_schedule()(0)),
                }
            )

        train_wall_s = 0.0
        total_bytes_seen = 0
        prev_loss: float | None = None
        max_loss_jump = 0.0
        num_loss_spikes = 0
        nan_count = 0

        jitter_rng = np.random.default_rng(707 + int(seed) * 997) if int(cfg.rope_pos_jitter) > 0 else None
        prefetcher: BatchPrefetcher | None = (
            BatchPrefetcher(
                sampler,
                model,
                total_steps=n_steps,
                use_embedding_segments=use_emb_seg,
                jitter_rng=jitter_rng,
                maxsize=8,
            )
            if (device == "cuda" and n_steps >= 8)
            else None
        )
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
                    )

                cpu_grads_before: dict[str, np.ndarray] | None = None
                if (step_idx in grad_set) and (not trainer.is_gpu):
                    cpu_grads_before = _extract_trainer_grads_f32(trainer, batch_np)

                t_s0 = time.perf_counter()
                loss_val = float(trainer.step(batch_np))
                train_wall_s += time.perf_counter() - t_s0

                total_bytes_seen += int(packed.n_raw_bytes)
                if not math.isfinite(loss_val):
                    nan_count += 1
                else:
                    if prev_loss is not None:
                        jump = loss_val - prev_loss
                        max_loss_jump = max(max_loss_jump, jump)
                        if jump > 0.5:
                            num_loss_spikes += 1
                    prev_loss = loss_val

                if step_idx in grad_set:
                    grads_f32 = (
                        _extract_trainer_grads_f32(trainer, batch_np)
                        if trainer.is_gpu
                        else (cpu_grads_before or {})
                    )
                    snorms = compute_stage_grad_norms(grads_f32)
                    sratios = grad_norm_ratios(snorms)
                    grad_norm_snapshots.append(
                        {
                            "step": int(step_idx),
                            "stage_grad_norms": snorms,
                            "grad_norm_ratios": sratios,
                        }
                    )

                step_done = step_idx + 1
                if step_done in snap_set and primary_val_batches:
                    aux_tr = trainer.last_aux()
                    tr_lm = float(np.asarray(aux_tr["lm_loss"], dtype=np.float64).reshape(-1)[0])
                    tr_bpb = (
                        compute_bpb(tr_lm, n_valid_tokens=packed.n_valid_tokens, n_raw_bytes=packed.n_raw_bytes)
                        if (math.isfinite(tr_lm) and packed.n_raw_bytes > 0)
                        else None
                    )
                    ev = evaluate_batches_bpb(
                        _eval_fn, model, primary_val_batches, use_embedding_segments=use_emb_seg
                    )
                    s0_r = ev.get("s0_router", {})
                    learning_curve.append(
                        {
                            "step": int(step_done),
                            "bytes_seen": int(total_bytes_seen),
                            "flops_seen": float(total_bytes_seen) * flops_per_byte_total,
                            "wall_s": float(train_wall_s),
                            "train_lm_bpb": tr_bpb,
                            "val_bpb": ev["bpb"],
                            "ratio_loss": ev["ratio_loss"],
                            "mor_loss": ev["mor_loss"],
                            "f_s0": s0_r.get("boundary_rate_F"),
                            "overflow_rate": s0_r.get("overflow_rate", 0.0),
                            "lr": float(trainer.lr),
                        }
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        # Final held-out evaluations across all target splits
        eval_results: dict[str, Any] = {}
        for split_label, batches in extra_eval_sets.items():
            want_coupling = bool(collect_coupling_on_primary and split_label == "mixed_val")
            eval_results[split_label] = evaluate_batches_bpb(
                _eval_fn,
                model,
                batches,
                use_embedding_segments=use_emb_seg,
                collect_coupling=want_coupling,
            )

        # Save checkpoint if requested
        saved_path_str: str | None = None
        if save_ckpt_path is not None:
            meta_doc: dict[str, Any] = {
                "run_id": run_id,
                "experiment": experiment,
                "budget": budget,
                "seed": int(seed),
                "train_steps": int(n_steps),
                "config_init": config_to_init_dict(cfg),
            }
            if ckpt_extra_meta:
                meta_doc.update(dict(ckpt_extra_meta))
            save_params_npz(save_ckpt_path, trainer.params, meta=meta_doc)
            saved_path_str = str(save_ckpt_path)

        if return_final_params:
            final_params_f32 = params_to_f32_numpy(trainer.params)

        total_run_wall_s = time.perf_counter() - run_t0
        ms_per_step = (1000.0 * train_wall_s) / float(max(1, n_steps))
        bytes_per_sec = float(total_bytes_seen) / max(train_wall_s, 1e-9)

        record: dict[str, Any] = {
            "run_id": run_id,
            "experiment": experiment,
            "variant": cfg.variant,
            "budget": budget,
            "scale": cfg.scale,
            "seed": int(seed),
            "device": device,
            "dtype": eff_dt,
            "params_total": int(cfg.parameter_count()),
            "param_breakdown": cfg.param_count_breakdown(),
            "mflops_per_byte": float(flops_info["mflops_per_byte"]),
            "flops_per_byte_breakdown": flops_info,
            "vram_mib": round(vram_mib, 3),
            "slab_peak_mib": round(slab_peak_mib, 3),
            "graph_nodes": graph_nodes,
            "train_steps": int(n_steps),
            "total_bytes_seen": int(total_bytes_seen),
            "wall_time_s": round(train_wall_s, 4),
            "total_run_wall_time_s": round(total_run_wall_s, 4),
            "ms_per_step": round(ms_per_step, 4),
            "bytes_per_sec": round(bytes_per_sec, 2),
            "max_single_step_loss_jump": round(float(max_loss_jump), 6),
            "num_loss_spikes_gt_0p5": int(num_loss_spikes),
            "nan_count": int(nan_count),
            "config_summary": {
                "loop_depth": int(cfg.loop_depth),
                "depth_mode": cfg.depth_mode,
                "injection_mode": cfg.injection_mode,
                "pos_mode": cfg.pos_mode,
                "num_prelude_layers": int(cfg.num_prelude_layers),
                "num_core_layers": int(cfg.num_core_layers),
                "num_coda_layers": int(cfg.num_coda_layers),
                "bptt_steps": cfg.bptt_steps,
                "detach_prelude": bool(cfg.detach_prelude),
                "core_lr_scale": float(cfg.core_lr_scale),
                "mor_loss_weight": float(cfg.mor_loss_weight),
                "m_cap_ratio": float(cfg.m_cap_ratio),
                "seq_len": int(cfg.seq_len),
                "main_seq_len": int(cfg.main_seq_len),
                "batch_size": int(cfg.batch_size),
                "z_loss_coeff": float(cfg.z_loss_coeff),
                "peak_lr": float(cfg.peak_lr),
                "min_lr": float(cfg.min_lr),
                "entropy_z_scale": float(cfg.entropy_z_scale),
                "residual_bypass_scale": float(cfg.residual_bypass_scale),
                "residual_proj_lr_scale": float(cfg.residual_proj_lr_scale),
                "rope_pos_jitter": int(cfg.rope_pos_jitter),
                "ratio_loss_weight": float(cfg.stages[0].ratio_loss_weight) if cfg.stages else 0.0,
            },
            "learning_curve": learning_curve,
            "eval": eval_results,
            "checkpoint_path": saved_path_str,
            "completed_utc": _utc_now(),
        }
        if grad_norm_snapshots:
            record["grad_norm_snapshots"] = grad_norm_snapshots
            totals = [float(g["stage_grad_norms"]["total"]) for g in grad_norm_snapshots]
            cores = [float(g["stage_grad_norms"]["core"]) for g in grad_norm_snapshots]
            record["grad_norm_summary"] = {
                "peak_total_grad_norm": float(max(totals)),
                "final_total_grad_norm": float(totals[-1]),
                "peak_core_grad_norm": float(max(cores)),
                "final_core_grad_norm": float(cores[-1]),
                "final_stage_grad_norms": grad_norm_snapshots[-1]["stage_grad_norms"],
                "final_grad_norm_ratios": grad_norm_snapshots[-1]["grad_norm_ratios"],
            }
        return record, final_params_f32
    finally:
        if not keep_trainer_open:
            release_resource(trainer, device=device)


# ---------------------------------------------------------------------------
# Summary & Interpolation Utilities
# ---------------------------------------------------------------------------


def _mean_std(vals: Sequence[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "n": len(clean),
    }


def _interpolate_curve(points: Sequence[tuple[float, float]], target_x: float) -> float | None:
    """Piecewise-linear interpolation on monotonically non-decreasing ``(x, y)`` pairs."""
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


def _attach_perturbation_deltas(eval_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute ``delta_bpb = bpb(regime) - bpb(clean)`` for Cartesia Part 2 perturbation evals."""
    clean_entry = eval_dict.get("pert_clean")
    clean_bpb = clean_entry.get("bpb") if isinstance(clean_entry, dict) else None
    summary: dict[str, Any] = {}
    for regime in PERTURBATION_REGIMES:
        entry = eval_dict.get(f"pert_{regime}")
        bpb = entry.get("bpb") if isinstance(entry, dict) else None
        delta = (float(bpb) - float(clean_bpb)) if (bpb is not None and clean_bpb is not None) else None
        summary[regime] = {"bpb": bpb, "delta_bpb": delta}
    return summary


# ---------------------------------------------------------------------------
# Experiment 1a: RQ1 2x2 Factorial Matrix (Iso-Param & Iso-FLOP, 2 Seeds)
# ---------------------------------------------------------------------------


def _summarize_exp1a(runs: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    domains = ("mixed_val", "fineweb_val", "nemotron_code_val", "enwik8_val")
    out: dict[str, dict[str, Any]] = {"iso_param": {}, "iso_flop": {}}
    for budget in ("iso_param", "iso_flop"):
        for variant in VARIANTS:
            recs: list[dict[str, Any]] = []
            for s in seeds:
                # bpe_smol is identical across iso_param and iso_flop — reference directly!
                eff_budget = "iso_param" if (budget == "iso_flop" and variant == "bpe_smol") else budget
                rid = f"exp1a_{eff_budget}_{variant}_s{s}"
                if rid in runs:
                    recs.append(runs[rid])
            if not recs:
                continue
            dom_stats = {
                dom: _mean_std([r["eval"].get(dom, {}).get("bpb") for r in recs]) for dom in domains
            }
            pert_stats: dict[str, Any] = {}
            for reg in PERTURBATION_REGIMES:
                pert_stats[reg] = {
                    "bpb": _mean_std([r.get("perturbations", {}).get(reg, {}).get("bpb") for r in recs]),
                    "delta_bpb": _mean_std(
                        [r.get("perturbations", {}).get(reg, {}).get("delta_bpb") for r in recs]
                    ),
                }
            out[budget][variant] = {
                "num_seeds": len(recs),
                "reused_from_iso_param": bool(budget == "iso_flop" and variant == "bpe_smol"),
                "params_total": recs[0]["params_total"],
                "mflops_per_byte": recs[0]["mflops_per_byte"],
                "vram_mib": _mean_std([r["vram_mib"] for r in recs]),
                "ms_per_step": _mean_std([r["ms_per_step"] for r in recs]),
                "bytes_per_sec": _mean_std([r["bytes_per_sec"] for r in recs]),
                "domains": dom_stats,
                "perturbations": pert_stats,
            }
    return out


def run_exp1a(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    seeds: Sequence[int],
    steps_override: int | None,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["1a"]
    steps = (2 if cpu_smoke else 2000) if steps_override is None else int(steps_override)
    pert_suite, pert_evals = bundle.get_perturbation_suite_and_batches()

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "1a",
            "title": "RQ1 2x2 Factorial Matrix on Real Multi-Domain Corpus (Iso-Param & Iso-FLOP)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "steps": steps,
            "seeds": list(seeds),
            "iso_param_budget_table": build_iso_budget_table("tiny_ci" if cpu_smoke else scale, budget="iso_param"),
            "iso_flop_budget_table": build_iso_budget_table("tiny_ci" if cpu_smoke else scale, budget="iso_flop"),
            "bpe_fragmentation": {
                reg: pert_suite["data"][reg].get("bpe_fragmentation") for reg in PERTURBATION_REGIMES
            },
            "iso_flop_bpe_reference": {f"s{s}": f"exp1a_iso_param_bpe_smol_s{s}" for s in seeds},
            "runs": {},
            "summary": {},
        },
    )

    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    schedule: list[tuple[str, str, int]] = []
    for variant in VARIANTS:
        for s in seeds:
            schedule.append(("iso_param", variant, int(s)))
    for variant in VARIANTS:
        if variant == "bpe_smol":
            continue  # identical to iso_param bpe_smol — zero duplicate compute!
        for s in seeds:
            schedule.append(("iso_flop", variant, int(s)))

    for budget, variant, s in schedule:
        run_id = f"exp1a_{budget}_{variant}_s{s}"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = (ckpt_dir / f"{run_id}.npz") if s == 0 else None
        if resume and run_id in receipt["runs"] and (ckpt_path is None or ckpt_path.exists()):
            print(f"[exp1a] RESUME skip {run_id}")
            continue

        cfg = make_experiment_config(variant, scale=scale, budget=budget, cpu_smoke=cpu_smoke, steps=steps)
        extra_evals: dict[str, list[Any]] = {
            dom: bundle.get_eval_batches_for_cfg(paired, cfg) for dom, paired in paired_domains.items()
        }
        for reg in PERTURBATION_REGIMES:
            extra_evals[f"pert_{reg}"] = bundle.get_eval_batches_for_cfg(pert_evals[reg], cfg)

        print(f"[exp1a] RUN {run_id} (params={cfg.parameter_count():,}, steps={steps}, device={device})")
        rec, _ = run_training_job(
            run_id=run_id,
            experiment="1a",
            cfg=cfg,
            budget=budget,
            seed=s,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=extra_evals["mixed_val"],
            extra_eval_sets=extra_evals,
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            save_ckpt_path=ckpt_path,
        )
        rec["perturbations"] = _attach_perturbation_deltas(rec["eval"])
        receipt["runs"][run_id] = rec
        receipt["summary"] = _summarize_exp1a(receipt["runs"], seeds)
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        print(
            f"[exp1a] DONE {run_id}: mixed_val_bpb={rec['eval']['mixed_val']['bpb']:.4f} "
            f"wall={rec['wall_time_s']:.2f}s ms/step={rec['ms_per_step']:.2f}"
        )

    receipt["summary"] = _summarize_exp1a(receipt["runs"], seeds)
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 1b: RQ1b Canonical enwik8 Byte-LM Benchmark
# ---------------------------------------------------------------------------


def _compute_iso_wall_clock_table(runs: Mapping[str, Any]) -> dict[str, Any]:
    curves: dict[str, list[tuple[float, float]]] = {}
    max_walls: list[float] = []
    for rid, rec in runs.items():
        pts: list[tuple[float, float]] = []
        for snap in rec.get("learning_curve", ()):
            if snap.get("val_bpb") is not None and snap.get("wall_s") is not None:
                pts.append((float(snap["wall_s"]), float(snap["val_bpb"])))
        if pts:
            curves[rid] = pts
            max_walls.append(pts[-1][0])
    if not max_walls:
        return {"matched_wall_s_grid": [], "by_run": {}}
    t_common = min(max_walls)
    grid = [round(t_common * frac, 4) for frac in (0.25, 0.50, 0.75, 1.00)]
    by_run: dict[str, Any] = {}
    for rid, pts in curves.items():
        by_run[rid] = {
            f"{t:.4f}s": _interpolate_curve(pts, t) for t in grid
        }
    return {"common_max_wall_s": round(t_common, 4), "matched_wall_s_grid": grid, "by_run": by_run}


def run_exp1b(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["1b"]
    steps = (2 if cpu_smoke else 2500) if steps_override is None else int(steps_override)
    variants_1b = ("bpe_smol", "looped_bpe_smol", "hnet1_smol", "looped_hnet1_smol", "looped_hnet2_smol")

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "1b",
            "title": "RQ1b Canonical enwik8 Byte-LM Benchmark (Iso-FLOP & Iso-Wall-Clock)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "steps": steps,
            "variants": list(variants_1b),
            "runs": {},
            "iso_wall_clock": {},
        },
    )

    train_corpus = bundle.get_split("enwik8", "train")
    bpe_enwik8 = bundle.get_bpe("enwik8")
    paired_val = bundle.get_paired_eval("enwik8", "val", bpe_key="enwik8")
    paired_test = bundle.get_paired_eval("enwik8", "test", bpe_key="enwik8")
    enwik8_bpt = float(paired_val["stats"]["bytes_per_token"])

    for variant in variants_1b:
        run_id = f"exp1b_enwik8_{variant}_s0"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"]:
            print(f"[exp1b] RESUME skip {run_id}")
            continue

        ov: dict[str, Any] = {}
        if variant in ("bpe_smol", "looped_bpe_smol"):
            ov["bpe_bytes_per_token"] = enwik8_bpt
        cfg = make_experiment_config(
            variant, scale=scale, budget="iso_flop", cpu_smoke=cpu_smoke, steps=steps, **ov
        )
        val_batches = bundle.get_eval_batches_for_cfg(paired_val, cfg)
        test_batches = bundle.get_eval_batches_for_cfg(paired_test, cfg)

        print(f"[exp1b] RUN {run_id} (params={cfg.parameter_count():,}, steps={steps})")
        rec, _ = run_training_job(
            run_id=run_id,
            experiment="1b",
            cfg=cfg,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_enwik8,
            primary_val_batches=val_batches,
            extra_eval_sets={"enwik8_val": val_batches, "enwik8_test": test_batches},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            save_ckpt_path=ckpt_path,
        )
        receipt["runs"][run_id] = rec
        receipt["iso_wall_clock"] = _compute_iso_wall_clock_table(receipt["runs"])
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        print(
            f"[exp1b] DONE {run_id}: val_bpb={rec['eval']['enwik8_val']['bpb']:.4f} "
            f"test_bpb={rec['eval']['enwik8_test']['bpb']:.4f}"
        )

    receipt["iso_wall_clock"] = _compute_iso_wall_clock_table(receipt["runs"])
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 1c: RQ1c Byte-Level Algorithmic Reasoning (ID & OOD)
# ---------------------------------------------------------------------------


def run_exp1c(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["1c"]
    steps = (2 if cpu_smoke else 2000) if steps_override is None else int(steps_override)

    arms: list[tuple[str, str, dict[str, Any]]] = [
        ("bpe_smol", "bpe_smol", {}),
        ("looped_bpe_smol", "looped_bpe_smol", {"loop_depth": 4}),
        ("hnet1_smol", "hnet1_smol", {}),
        ("looped_hnet1_smol", "looped_hnet1_smol", {"loop_depth": 4}),
        (
            "looped_hnet1_smol_loopformer",
            "looped_hnet1_smol",
            {"loop_depth": 4, "injection_mode": "loopformer"},
        ),
    ]

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "1c",
            "title": "RQ1c Byte-Level Algorithmic Reasoning (ID & OOD Answer-Span BPB + Exact-Match)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "steps": steps,
            "tasks": list(ALGO_TASKS),
            "runs": {},
        },
    )

    train_corpus = bundle.get_split("algorithmic", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    algo_suite = bundle.get_algorithmic_eval_suite()

    for arm_name, variant, ov in arms:
        run_id = f"exp1c_{arm_name}"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"] and ckpt_path.exists():
            print(f"[exp1c] RESUME skip {run_id}")
            continue

        cfg = make_experiment_config(
            variant, scale=scale, budget="iso_param", cpu_smoke=cpu_smoke, steps=steps, **ov
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        id_all_batches = algo_suite["splits"]["id"]["all"][b_key]
        ood_all_batches = algo_suite["splits"]["ood"]["all"][b_key]

        print(f"[exp1c] RUN {run_id} (params={cfg.parameter_count():,}, r={cfg.loop_depth}, steps={steps})")
        rec, final_params = run_training_job(
            run_id=run_id,
            experiment="1c",
            cfg=cfg,
            budget="iso_param",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=id_all_batches,
            extra_eval_sets={"id_full_doc": id_all_batches, "ood_full_doc": ood_all_batches},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            save_ckpt_path=ckpt_path,
            ckpt_extra_meta={"arm_name": arm_name, "algorithmic": True},
            return_final_params=True,
        )
        assert final_params is not None
        eval_model = LoopedHNetSmolModel(cfg)
        rec["algorithmic_eval"] = evaluate_algorithmic_model(
            eval_model,
            final_params,
            algo_suite,
            device=device,
            dtype=cfg.dtype,
            batch_size=int(cfg.batch_size),
        )
        del final_params
        gc.collect()

        receipt["runs"][run_id] = rec
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        id_m = rec["algorithmic_eval"]["splits"]["id"]["all"]
        ood_m = rec["algorithmic_eval"]["splits"]["ood"]["all"]
        print(
            f"[exp1c] DONE {run_id}: ID ans_bpb={id_m['answer_bpb']} EM={id_m['teacher_forced_exact_match']:.3f} | "
            f"OOD ans_bpb={ood_m['answer_bpb']} EM={ood_m['teacher_forced_exact_match']:.3f}"
        )

    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 2: RQ2 2-D Router Coupling & Double-Halting Dilemma
# ---------------------------------------------------------------------------


def run_exp2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["2"]
    steps = (2 if cpu_smoke else 1500) if steps_override is None else int(steps_override)

    arms: list[tuple[str, dict[str, Any]]] = [
        ("fixed_r4", {"depth_mode": "fixed", "loop_depth": 4}),
        ("ouro_naive_m01", {"depth_mode": "ouro", "loop_depth": 4, "mor_loss_weight": 0.01}),
        ("ouro_strong_m05", {"depth_mode": "ouro", "loop_depth": 4, "mor_loss_weight": 0.05}),
        ("ouro_zero_reg", {"depth_mode": "ouro", "loop_depth": 4, "mor_loss_weight": 0.0}),
        ("ouro_staged", {"staged": True, "depth_mode": "ouro", "loop_depth": 4, "mor_loss_weight": 0.01}),
        ("fixed_prior", {"depth_mode": "fixed_prior", "loop_depth": 4}),
        ("entropy_coupled", {"depth_mode": "entropy_coupled", "loop_depth": 4}),
    ]

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "2",
            "title": "RQ2 2-D Router Coupling & Double-Halting Dilemma (looped_hnet1_smol, r=4)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "steps": steps,
            "arms": [a[0] for a in arms],
            "runs": {},
        },
    )

    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    for arm_name, spec in arms:
        run_id = f"exp2_{arm_name}"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"] and ckpt_path.exists():
            print(f"[exp2] RESUME skip {run_id}")
            continue

        if spec.get("staged"):
            # Stage 1: warm up H-Net router at loop_depth=1 (500 steps on GPU, 2 in smoke)
            steps_s1 = max(1, steps // 3)
            steps_s2 = max(1, steps - steps_s1)
            cfg_s1 = make_experiment_config(
                "looped_hnet1_smol",
                scale=scale,
                budget="iso_flop",
                cpu_smoke=cpu_smoke,
                steps=steps,
                depth_mode="fixed",
                loop_depth=1,
            )
            val_sets_s1 = {
                "mixed_val": bundle.get_eval_batches_for_cfg(paired_domains["mixed_val"], cfg_s1)
            }
            print(f"[exp2] RUN {run_id} Stage 1 (r=1 warmup, {steps_s1} steps)")
            rec_s1, params_s1 = run_training_job(
                run_id=f"{run_id}_stage1_r1",
                experiment="2",
                cfg=cfg_s1,
                budget="iso_flop",
                seed=0,
                train_corpus=train_corpus,
                bpe=bpe_mixed,
                primary_val_batches=val_sets_s1["mixed_val"],
                extra_eval_sets=val_sets_s1,
                device=device,
                cpu_smoke=cpu_smoke,
                steps=steps_s1,
                return_final_params=True,
            )
            assert params_s1 is not None

            # Stage 2: exact weight transfer + fresh Ouro exit gate & adapt_norm
            decay_frac_s2 = min(0.95, max(0.05, (0.15 * float(steps)) / float(steps_s2)))
            cfg_s2 = make_experiment_config(
                "looped_hnet1_smol",
                scale=scale,
                budget="iso_flop",
                cpu_smoke=cpu_smoke,
                steps=steps_s2,
                depth_mode="ouro",
                loop_depth=4,
                mor_loss_weight=float(spec["mor_loss_weight"]),
                warmup_steps=0,
                wsd_decay_fraction=decay_frac_s2,
            )
            target_model = LoopedHNetSmolModel(cfg_s2)
            init_s2, transferred_keys, fresh_keys = transfer_params(target_model, params_s1, seed=0)
            del params_s1
            gc.collect()

            extra_evals = {
                dom: bundle.get_eval_batches_for_cfg(paired, cfg_s2) for dom, paired in paired_domains.items()
            }
            print(
                f"[exp2] RUN {run_id} Stage 2 (ouro r=4, {steps_s2} steps, "
                f"transferred={len(transferred_keys)}, fresh={fresh_keys})"
            )
            rec, _ = run_training_job(
                run_id=run_id,
                experiment="2",
                cfg=cfg_s2,
                budget="iso_flop",
                seed=0,
                train_corpus=train_corpus,
                bpe=bpe_mixed,
                primary_val_batches=extra_evals["mixed_val"],
                extra_eval_sets=extra_evals,
                device=device,
                cpu_smoke=cpu_smoke,
                steps=steps_s2,
                init_params_f32=init_s2,
                collect_coupling_on_primary=True,
                save_ckpt_path=ckpt_path,
                ckpt_extra_meta={"arm_name": arm_name, "staged": True},
            )
            rec["stage1_warmup"] = {
                "steps": steps_s1,
                "wall_time_s": rec_s1["wall_time_s"],
                "total_bytes_seen": rec_s1["total_bytes_seen"],
                "final_mixed_val_bpb": rec_s1["eval"]["mixed_val"]["bpb"],
                "transferred_param_count": len(transferred_keys),
                "fresh_param_keys": fresh_keys,
            }
            rec["total_combined_steps"] = int(steps_s1 + steps_s2)
            rec["total_combined_wall_time_s"] = round(rec_s1["wall_time_s"] + rec["wall_time_s"], 4)
        else:
            cfg = make_experiment_config(
                "looped_hnet1_smol",
                scale=scale,
                budget="iso_flop",
                cpu_smoke=cpu_smoke,
                steps=steps,
                **spec,
            )
            extra_evals = {
                dom: bundle.get_eval_batches_for_cfg(paired, cfg) for dom, paired in paired_domains.items()
            }
            print(f"[exp2] RUN {run_id} (depth_mode={cfg.depth_mode}, mor={cfg.mor_loss_weight}, steps={steps})")
            rec, _ = run_training_job(
                run_id=run_id,
                experiment="2",
                cfg=cfg,
                budget="iso_flop",
                seed=0,
                train_corpus=train_corpus,
                bpe=bpe_mixed,
                primary_val_batches=extra_evals["mixed_val"],
                extra_eval_sets=extra_evals,
                device=device,
                cpu_smoke=cpu_smoke,
                steps=steps,
                collect_coupling_on_primary=True,
                save_ckpt_path=ckpt_path,
                ckpt_extra_meta={"arm_name": arm_name},
            )

        receipt["runs"][run_id] = rec
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        mv = rec["eval"]["mixed_val"]
        coup = mv.get("coupling", {})
        dep = mv.get("depth", {})
        print(
            f"[exp2] DONE {run_id}: mixed_bpb={mv['bpb']:.4f} "
            f"E[r]={dep.get('mean_expected_depth', 0.0):.2f} "
            f"pearson(len,r)={coup.get('pearson_len_depth', 0.0):+.3f} "
            f"spearman(len,r)={coup.get('spearman_len_depth', 0.0):+.3f}"
        )

    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 3: RQ3 All 6 Architectural Failure-Mode & Surprise Ablations
# ---------------------------------------------------------------------------


def run_exp3(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
    sub_filter: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["3"]
    steps = (2 if cpu_smoke else 1200) if steps_override is None else int(steps_override)
    grad_steps = _grad_norm_schedule(steps, cpu_smoke=cpu_smoke)

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "3",
            "title": "RQ3 Architectural Failure-Mode & Surprise Ablations (3a-3f)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "steps": steps,
            "grad_norm_steps": list(grad_steps),
            "runs": {},
            "by_sub_ablation": {},
        },
    )

    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    # (sub_key, run_id, overrides, extra_flags)
    jobs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
        # (3a) Natural Mamba-2 Prelude/Coda
        ("3a", "exp3a_pre0_coda0", {"loop_depth": 3, "num_prelude_layers": 0, "num_coda_layers": 0}, {}),
        ("3a", "exp3a_pre1_coda1", {"loop_depth": 3, "num_prelude_layers": 1, "num_coda_layers": 1}, {}),
        # (3b) TBPTT Gradient Severance (r=4) + exact per-stage gradient norms!
        (
            "3b",
            "exp3b_full_bptt_k4",
            {"loop_depth": 4, "bptt_steps": None, "detach_prelude": True},
            {"capture_grads": True},
        ),
        (
            "3b",
            "exp3b_tbptt_k1_detach_pre_true",
            {"loop_depth": 4, "bptt_steps": 1, "detach_prelude": True},
            {"capture_grads": True},
        ),
        (
            "3b",
            "exp3b_tbptt_k1_detach_pre_false",
            {"loop_depth": 4, "bptt_steps": 1, "detach_prelude": False},
            {"capture_grads": True},
        ),
        (
            "3b",
            "exp3b_tbptt_k2_detach_pre_false",
            {"loop_depth": 4, "bptt_steps": 2, "detach_prelude": False},
            {"capture_grads": True},
        ),
        # (3c) Dynamic Positional Encoding (r=3)
        ("3c", "exp3c_pos_chunk_index_3_1", {"loop_depth": 3, "pos_mode": "chunk_index_3_1"}, {}),
        ("3c", "exp3c_pos_byte_offset_3_1", {"loop_depth": 3, "pos_mode": "byte_offset_3_1"}, {}),
        ("3c", "exp3c_pos_pure_nope", {"loop_depth": 3, "pos_mode": "pure_nope"}, {}),
        ("3c", "exp3c_pos_all_rope", {"loop_depth": 3, "pos_mode": "all_rope"}, {}),
        # (3d) Weight-Tied Core LR Variance Scaling (r=4)
        ("3d", "exp3d_core_lr_1.0", {"loop_depth": 4, "core_lr_scale": 1.0}, {"capture_grads": True}),
        ("3d", "exp3d_core_lr_0.5", {"loop_depth": 4, "core_lr_scale": 0.5}, {"capture_grads": True}),
        ("3d", "exp3d_core_lr_0.25", {"loop_depth": 4, "core_lr_scale": 0.25}, {"capture_grads": True}),
        ("3d", "exp3d_core_lr_2.0", {"loop_depth": 4, "core_lr_scale": 2.0}, {"capture_grads": True}),
        # (3e) Loop Injection & Shortcut Modulation (r=4) -> save checkpoints for Exp 4!
        ("3e", "exp3e_none", {"loop_depth": 4, "injection_mode": "none"}, {"save_ckpt": "exp3e_none.npz"}),
        ("3e", "exp3e_huginn", {"loop_depth": 4, "injection_mode": "huginn"}, {"save_ckpt": "exp3e_huginn.npz"}),
        (
            "3e",
            "exp3e_loopformer",
            {"loop_depth": 4, "injection_mode": "loopformer"},
            {"save_ckpt": "exp3e_loopformer.npz"},
        ),
        # (3f) Static Chunk Capacity Pressure (r=3)
        ("3f", "exp3f_mcap_0p50", {"loop_depth": 3}, {"m_cap_frac": 0.50}),
        ("3f", "exp3f_mcap_0p25", {"loop_depth": 3}, {"m_cap_frac": 0.25}),
        ("3f", "exp3f_mcap_0p16", {"loop_depth": 3}, {"m_cap_frac": 0.16}),
        ("3f", "exp3f_mcap_0p10", {"loop_depth": 3}, {"m_cap_frac": 0.10}),
    ]

    for sub_key, run_id, ov, flags in jobs:
        if sub_filter is not None and sub_key not in sub_filter:
            continue
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_name = flags.get("save_ckpt")
        ckpt_path = (ckpt_dir / str(ckpt_name)) if ckpt_name else None
        if resume and run_id in receipt["runs"] and (ckpt_path is None or ckpt_path.exists()):
            print(f"[exp3] RESUME skip {run_id}")
            continue

        cfg = make_experiment_config(
            "looped_hnet1_smol",
            scale=scale,
            budget="iso_flop",
            cpu_smoke=cpu_smoke,
            steps=steps,
            **ov,
        )
        m_cap_frac = flags.get("m_cap_frac")
        if m_cap_frac is not None:
            cfg = _stage_m_cap_override(cfg, float(m_cap_frac), cpu_smoke=cpu_smoke)

        extra_evals = {
            dom: bundle.get_eval_batches_for_cfg(paired, cfg) for dom, paired in paired_domains.items()
        }
        want_grads = bool(flags.get("capture_grads", False))
        print(
            f"[exp3/{sub_key}] RUN {run_id} (r={cfg.loop_depth}, m_cap={cfg.main_seq_len}, "
            f"grads={want_grads}, steps={steps})"
        )
        rec, _ = run_training_job(
            run_id=run_id,
            experiment=f"3_{sub_key}",
            cfg=cfg,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=extra_evals["mixed_val"],
            extra_eval_sets=extra_evals,
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            grad_norm_steps=(grad_steps if want_grads else ()),
            save_ckpt_path=ckpt_path,
            ckpt_extra_meta={"sub_ablation": sub_key, "run_id": run_id},
        )
        rec["sub_ablation"] = sub_key
        if m_cap_frac is not None:
            rec["m_cap_frac"] = float(m_cap_frac)
            rec["m_cap_chunks"] = int(cfg.stages[0].max_chunks)
        receipt["runs"][run_id] = rec
        receipt["by_sub_ablation"].setdefault(sub_key, [])
        if run_id not in receipt["by_sub_ablation"][sub_key]:
            receipt["by_sub_ablation"][sub_key].append(run_id)
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        mv = rec["eval"]["mixed_val"]
        s0_r = mv.get("s0_router", {})
        print(
            f"[exp3/{sub_key}] DONE {run_id}: mixed_bpb={mv['bpb']:.4f} "
            f"F={s0_r.get('boundary_rate_F', 0.0):.4f} ovf={s0_r.get('overflow_rate', 0.0):.3f} "
            f"slab={rec['slab_peak_mib']:.1f}MiB"
        )

    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 4: RQ3f Test-Time Compute Scaling & Perturbation Repair
# ---------------------------------------------------------------------------


def _summarize_exp4_repair(
    sweeps: Mapping[str, Any],
    model_r_train: Mapping[str, int],
    r_values: Sequence[int],
) -> dict[str, Any]:
    repair: dict[str, Any] = {}
    for model_label, r_tr in model_r_train.items():
        base_key = f"{model_label}_r{r_tr}"
        base_entry = sweeps.get(base_key)
        if not isinstance(base_entry, dict) or base_entry.get("kind") != "lm":
            continue
        base_perts = base_entry.get("perturbations", {})
        by_regime: dict[str, Any] = {}
        for reg in PERTURBATION_REGIMES:
            b_ref = base_perts.get(reg, {}).get("bpb")
            series: dict[str, Any] = {}
            for r_val in r_values:
                ent = sweeps.get(f"{model_label}_r{r_val}")
                if not isinstance(ent, dict):
                    continue
                b_cur = ent.get("perturbations", {}).get(reg, {}).get("bpb")
                rep = (float(b_cur) - float(b_ref)) if (b_cur is not None and b_ref is not None) else None
                series[f"r{r_val}"] = {
                    "bpb": b_cur,
                    "repair_vs_r_train": rep,
                    "delta_vs_clean": ent.get("perturbations", {}).get(reg, {}).get("delta_bpb"),
                }
            by_regime[reg] = series
        repair[model_label] = {"r_train": int(r_tr), "regimes": by_regime}
    return repair


def run_exp4(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["4"]
    r_values = (1, 2, 4, 6) if cpu_smoke else (1, 2, 3, 4, 6, 8, 12)
    elastic_half_steps = (1 if cpu_smoke else 750) if steps_override is None else max(1, int(steps_override) // 2)

    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "4",
            "title": "RQ3f Test-Time Compute Scaling & Perturbation Repair (r_test sweep + WSD Elastic-Depth)",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "r_test_values": list(r_values),
            "elastic_training": {},
            "missing_checkpoints": {},
            "sweeps": {},
            "perturbation_repair": {},
        },
    )

    # 1. Train ONE WSD Elastic-Depth model: r=2 (750 steps) -> exact transfer -> r=4 (750 steps)
    elastic_label = "exp4_wsd_elastic_r2_to_r4"
    elastic_ckpt = ckpt_dir / f"{elastic_label}.npz"
    if (not (resume and receipt.get("elastic_training") and elastic_ckpt.exists())) and (
        only_runs is None or elastic_label in only_runs
    ):
        train_corpus = bundle.get_split("mixed", "train")
        bpe_mixed = bundle.get_bpe("mixed")
        paired_mixed = bundle.get_paired_eval("mixed", "val", bpe_key="mixed")
        total_el = 2 * elastic_half_steps

        cfg_p1 = make_experiment_config(
            "looped_hnet1_smol",
            scale=scale,
            budget="iso_flop",
            cpu_smoke=cpu_smoke,
            steps=total_el,
            loop_depth=2,
            depth_mode="fixed",
            injection_mode="huginn",
        )
        val_b = bundle.get_eval_batches_for_cfg(paired_mixed, cfg_p1)
        print(f"[exp4] RUN {elastic_label} Phase 1 (r=2, {elastic_half_steps} steps)")
        rec_p1, params_p1 = run_training_job(
            run_id=f"{elastic_label}_p1_r2",
            experiment="4",
            cfg=cfg_p1,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=val_b,
            extra_eval_sets={"mixed_val": val_b},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=elastic_half_steps,
            return_final_params=True,
        )
        assert params_p1 is not None

        cfg_p2 = make_experiment_config(
            "looped_hnet1_smol",
            scale=scale,
            budget="iso_flop",
            cpu_smoke=cpu_smoke,
            steps=elastic_half_steps,
            loop_depth=4,
            depth_mode="fixed",
            injection_mode="huginn",
            warmup_steps=0,
            wsd_decay_fraction=0.30,
            wsd_decay_style="1-sqrt",
        )
        print(f"[exp4] RUN {elastic_label} Phase 2 (r=4 WSD 1-sqrt decay, {elastic_half_steps} steps)")
        rec_p2, _ = run_training_job(
            run_id=elastic_label,
            experiment="4",
            cfg=cfg_p2,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=val_b,
            extra_eval_sets={"mixed_val": val_b},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=elastic_half_steps,
            init_params_f32=params_p1,
            save_ckpt_path=elastic_ckpt,
            ckpt_extra_meta={"elastic_depth": "r2_to_r4"},
        )
        del params_p1
        gc.collect()
        receipt["elastic_training"] = {
            "phase1_r2": rec_p1,
            "phase2_r4": rec_p2,
            "checkpoint_path": str(elastic_ckpt),
        }
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)

    # 2. Sweep r_test across all saved checkpoints
    targets: list[tuple[str, Path, str]] = [
        ("exp3e_none", ckpt_dir / "exp3e_none.npz", "lm"),
        ("exp3e_huginn", ckpt_dir / "exp3e_huginn.npz", "lm"),
        ("exp3e_loopformer", ckpt_dir / "exp3e_loopformer.npz", "lm"),
        ("exp2_fixed_prior", ckpt_dir / "exp2_fixed_prior.npz", "lm"),
        ("exp2_entropy_coupled", ckpt_dir / "exp2_entropy_coupled.npz", "lm"),
        (elastic_label, elastic_ckpt, "lm"),
        ("exp1c_looped_hnet1_smol", ckpt_dir / "exp1c_looped_hnet1_smol.npz", "algo"),
    ]

    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }
    _pert_suite, pert_evals = bundle.get_perturbation_suite_and_batches()
    algo_suite = bundle.get_algorithmic_eval_suite()
    model_r_train: dict[str, int] = {}

    for label, ckpt_path, kind in targets:
        if not ckpt_path.exists():
            receipt["missing_checkpoints"][label] = str(ckpt_path)
            print(f"[exp4] WARN missing checkpoint for {label}: {ckpt_path}")
            continue
        params_f32, meta = load_params_npz(ckpt_path)
        base_cfg = config_from_init_dict(meta["config_init"])
        base_model = LoopedHNetSmolModel(base_cfg)
        model_r_train[label] = int(base_cfg.effective_train_loop_depth)

        for r_val in r_values:
            sweep_key = f"{label}_r{r_val}"
            if only_runs is not None and sweep_key not in only_runs and label not in only_runs:
                continue
            if resume and sweep_key in receipt["sweeps"]:
                print(f"[exp4] RESUME skip {sweep_key}")
                continue

            eval_model = base_model.build_eval_model_with_depth(int(r_val), include_z_loss=False)
            print(f"[exp4] EVAL {sweep_key} (kind={kind}, r_train={base_cfg.effective_train_loop_depth} -> r_test={r_val})")
            t0 = time.perf_counter()
            if kind == "algo":
                algo_res = evaluate_algorithmic_model(
                    eval_model,
                    params_f32,
                    algo_suite,
                    device=device,
                    dtype=eval_model.cfg.dtype,
                    batch_size=int(eval_model.cfg.batch_size),
                )
                entry: dict[str, Any] = {
                    "model": label,
                    "kind": "algo",
                    "r_train": int(base_cfg.effective_train_loop_depth),
                    "r_test": int(r_val),
                    "depth_mode": eval_model.cfg.depth_mode,
                    "injection_mode": eval_model.cfg.injection_mode,
                    "eval_wall_s": round(time.perf_counter() - t0, 4),
                    "algorithmic_eval": algo_res,
                    "contraction": algo_res["splits"]["ood"]["all"].get("contraction"),
                }
            else:
                eval_runner = ForwardEvalRunner(
                    eval_model,
                    params_f32,
                    batch_size=int(eval_model.cfg.batch_size),
                    device=device,
                    dtype=eval_model.cfg.dtype,
                    return_h_final=False,
                )
                try:
                    use_emb_seg = device == "cuda"
                    eval_map: dict[str, Any] = {}
                    for dom, paired in paired_domains.items():
                        batches = bundle.get_eval_batches_for_cfg(paired, eval_model.cfg)
                        eval_map[dom] = evaluate_batches_bpb(
                            eval_runner.eval_step, eval_model, batches, use_embedding_segments=use_emb_seg
                        )
                    for reg in PERTURBATION_REGIMES:
                        batches = bundle.get_eval_batches_for_cfg(pert_evals[reg], eval_model.cfg)
                        eval_map[f"pert_{reg}"] = evaluate_batches_bpb(
                            eval_runner.eval_step, eval_model, batches, use_embedding_segments=use_emb_seg
                        )
                finally:
                    release_resource(eval_runner, device=device)

                entry = {
                    "model": label,
                    "kind": "lm",
                    "r_train": int(base_cfg.effective_train_loop_depth),
                    "r_test": int(r_val),
                    "depth_mode": eval_model.cfg.depth_mode,
                    "injection_mode": eval_model.cfg.injection_mode,
                    "eval_wall_s": round(time.perf_counter() - t0, 4),
                    "eval": eval_map,
                    "perturbations": _attach_perturbation_deltas(eval_map),
                    "contraction": eval_map["mixed_val"].get("contraction"),
                }

            receipt["sweeps"][sweep_key] = entry
            receipt["perturbation_repair"] = _summarize_exp4_repair(receipt["sweeps"], model_r_train, r_values)
            receipt["updated_utc"] = _utc_now()
            atomic_write_json(receipt_path, receipt)

        del params_f32
        gc.collect()

    receipt["perturbation_repair"] = _summarize_exp4_repair(receipt["sweeps"], model_r_train, r_values)
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 5: RQ4 Mechanistic Interpretability & Diagnostic Extraction
# ---------------------------------------------------------------------------


def _build_mechanistic_snippets(bundle: CorpusBundle, *, max_snippet_bytes: int) -> dict[str, bytes]:
    """Select deterministic unseen real snippets across prose, Python, C++, multilingual XML & algo."""
    cap = max(32, int(max_snippet_bytes))

    def _trim_utf8(raw: bytes) -> bytes:
        if len(raw) <= cap:
            return raw
        return raw[:cap].decode("utf-8", errors="ignore").encode("utf-8")

    # 1. FineWeb prose
    fw = bundle.get_split("fineweb", "val")
    fw_snip = fw.get_doc_bytes(0)
    for i in range(min(32, fw.num_docs)):
        cand = fw.get_doc_bytes(i)
        if len(cand) >= min(180, cap):
            fw_snip = cand
            break

    # 2. Nemotron Python & C++ code
    code = bundle.get_split("nemotron_code", "val")
    py_snip: bytes | None = None
    cpp_snip: bytes | None = None
    for i in range(min(256, code.num_docs)):
        cand = code.get_doc_bytes(i)
        if py_snip is None and (b"def " in cand and (b"import " in cand or b"return " in cand)):
            py_snip = cand
        if cpp_snip is None and (b"#include" in cand or b"std::" in cand or b"int main(" in cand):
            cpp_snip = cand
        if py_snip is not None and cpp_snip is not None:
            break
    if py_snip is None:
        py_snip = code.get_doc_bytes(min(1, code.num_docs - 1))
    if cpp_snip is None:
        cpp_snip = (
            b"#include <vector>\n"
            b"int carry_sum(const std::vector<int>& a) {\n"
            b"    int acc = 0;\n"
            b"    for (int x : a) acc += x;\n"
            b"    return acc;\n"
            b"}\n"
        )

    # 3. enwik8 multilingual UTF-8 / Wikipedia XML
    if bundle.cpu_smoke:
        tiny = bundle.get_split("enwik8", "val")
        wiki_snip = tiny.get_doc_bytes(min(2, tiny.num_docs - 1))
    else:
        wiki_val = bundle.get_split("enwik8", "val")
        multi_docs, _meta = extract_enwik8_multilingual_docs(wiki_val, target_bytes=4096)
        wiki_snip = multi_docs[0] if multi_docs else wiki_val.get_doc_bytes(0)

    # 4. Algorithmic multi-digit carry addition & multi-hop variable binding (unseen OOD!)
    carry_exs = generate_task_examples("carry_add", "ood", n_examples=8, seed=999)
    bind_exs = generate_task_examples("var_bind", "ood", n_examples=8, seed=999)
    carry_snip = b"".join(ex.doc_bytes for ex in carry_exs)
    bind_snip = b"".join(ex.doc_bytes for ex in bind_exs)

    return {
        "fineweb_prose": _trim_utf8(fw_snip),
        "nemotron_python": _trim_utf8(py_snip),
        "nemotron_cpp": _trim_utf8(cpp_snip),
        "enwik8_multilingual": _trim_utf8(wiki_snip),
        "algo_carry_add": _trim_utf8(carry_snip),
        "algo_var_bind": _trim_utf8(bind_snip),
    }


def _aggregate_exp3_grad_diagnosis(out_dir: Path) -> dict[str, Any]:
    exp3_path = out_dir / RECEIPT_FILES["3"]
    if not exp3_path.exists():
        return {"available": False, "source": str(exp3_path)}
    exp3 = json.loads(exp3_path.read_text(encoding="utf-8"))
    runs = exp3.get("runs", {})
    tbptt_table: list[dict[str, Any]] = []
    core_lr_table: list[dict[str, Any]] = []
    for rid, rec in runs.items():
        if rid.startswith("exp3b_"):
            gs = rec.get("grad_norm_summary", {})
            tbptt_table.append(
                {
                    "run_id": rid,
                    "bptt_steps": rec["config_summary"]["bptt_steps"],
                    "detach_prelude": rec["config_summary"]["detach_prelude"],
                    "mixed_val_bpb": rec["eval"]["mixed_val"]["bpb"],
                    "slab_peak_mib": rec["slab_peak_mib"],
                    "ms_per_step": rec["ms_per_step"],
                    "final_stage_grad_norms": gs.get("final_stage_grad_norms"),
                    "final_grad_norm_ratios": gs.get("final_grad_norm_ratios"),
                    "snapshots": rec.get("grad_norm_snapshots", []),
                }
            )
        elif rid.startswith("exp3d_"):
            gs = rec.get("grad_norm_summary", {})
            core_lr_table.append(
                {
                    "run_id": rid,
                    "core_lr_scale": rec["config_summary"]["core_lr_scale"],
                    "mixed_val_bpb": rec["eval"]["mixed_val"]["bpb"],
                    "peak_total_grad_norm": gs.get("peak_total_grad_norm"),
                    "final_total_grad_norm": gs.get("final_total_grad_norm"),
                    "peak_core_grad_norm": gs.get("peak_core_grad_norm"),
                    "final_core_grad_norm": gs.get("final_core_grad_norm"),
                    "max_single_step_loss_jump": rec["max_single_step_loss_jump"],
                    "num_loss_spikes_gt_0p5": rec["num_loss_spikes_gt_0p5"],
                }
            )
    return {
        "available": True,
        "source": str(exp3_path),
        "exp3b_tbptt_gradient_flow": tbptt_table,
        "exp3d_core_lr_variance": core_lr_table,
    }


def run_exp5(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["5"]
    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "5",
            "title": "RQ4 Mechanistic Interpretability: 2-D Compute Maps, Per-Domain Coupling & Grad Flow",
            "scale": "tiny_ci" if cpu_smoke else scale,
            "device": device,
            "missing_checkpoints": {},
            "models": {},
            "gradient_flow_diagnosis": {},
        },
    )

    ckpt_targets: list[tuple[str, Path]] = [
        ("exp1a_iso_flop_looped_hnet1_smol_s0", ckpt_dir / "exp1a_iso_flop_looped_hnet1_smol_s0.npz"),
        ("exp2_ouro_naive_m01", ckpt_dir / "exp2_ouro_naive_m01.npz"),
        ("exp2_entropy_coupled", ckpt_dir / "exp2_entropy_coupled.npz"),
        ("exp2_fixed_prior", ckpt_dir / "exp2_fixed_prior.npz"),
        ("exp1c_looped_hnet1_smol", ckpt_dir / "exp1c_looped_hnet1_smol.npz"),
    ]

    paired_domains = {
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    for label, ckpt_path in ckpt_targets:
        if only_runs is not None and label not in only_runs:
            continue
        if resume and label in receipt["models"]:
            print(f"[exp5] RESUME skip {label}")
            continue
        if not ckpt_path.exists():
            receipt["missing_checkpoints"][label] = str(ckpt_path)
            print(f"[exp5] WARN missing checkpoint for {label}: {ckpt_path}")
            continue

        params_f32, meta = load_params_npz(ckpt_path)
        cfg = config_from_init_dict(meta["config_init"])
        model = LoopedHNetSmolModel(cfg)
        snippets = _build_mechanistic_snippets(bundle, max_snippet_bytes=min(256, int(cfg.seq_len)))

        print(f"[exp5] PROBE {label} (depth_mode={cfg.depth_mode}, r={cfg.loop_depth})")
        eval_runner = ForwardEvalRunner(
            model,
            params_f32,
            batch_size=int(cfg.batch_size),
            device=device,
            dtype=cfg.dtype,
            return_h_final=False,
        )
        try:
            use_emb_seg = device == "cuda"
            snippet_maps: dict[str, Any] = {}
            for snip_name, raw_snip in snippets.items():
                packed_list = pack_documents_to_batches(
                    [raw_snip],
                    batch_size=int(cfg.batch_size),
                    seq_len=int(cfg.seq_len),
                    bpe=None,
                )
                pb = packed_list[0]
                batch_np = model.prepare_batch_numpy(pb, use_embedding_segments=use_emb_seg)
                _loss, aux = eval_runner.eval_step(batch_np)
                row0_bytes = pb.input_ids[0].astype(np.uint8).tobytes()
                cmap = extract_2d_compute_map(
                    row0_bytes,
                    aux,
                    batch_idx=0,
                    max_bytes=min(256, len(raw_snip)),
                )
                snippet_maps[snip_name] = {
                    "snippet_bytes": len(raw_snip),
                    "rendered_map": cmap["rendered_map"],
                    "formatted_table": format_2d_compute_table(cmap, max_chunks=32),
                    "num_valid_chunks": cmap["num_valid_chunks"],
                    "mean_chunk_len": cmap["mean_chunk_len"],
                    "empirical_compression": cmap["empirical_compression"],
                    "mean_expected_depth": cmap["mean_expected_depth"],
                    "depth_std": cmap["depth_std"],
                    "pearson_len_depth": cmap["pearson_len_depth"],
                    "spearman_len_depth": cmap["spearman_len_depth"],
                    "pearson_prob_depth": cmap["pearson_prob_depth"],
                    "spearman_prob_depth": cmap["spearman_prob_depth"],
                    "overflow_rate": cmap["overflow_rate"],
                    "contraction": (
                        summarize_trajectory_contraction(aux["step_deltas"]) if "step_deltas" in aux else None
                    ),
                    "chunks": cmap["chunks"][:48],
                }

            # Multi-batch per-domain empirical compression, coupling & contraction curves
            per_domain_stats: dict[str, Any] = {}
            for dom, paired in paired_domains.items():
                dom_batches = bundle.get_eval_batches_for_cfg(paired, cfg)
                # Cap to 4 batches on GPU / 2 in smoke for brisk mechanistic stats over thousands of chunks
                dom_batches = dom_batches[: (2 if cpu_smoke else 4)]
                per_domain_stats[dom] = evaluate_batches_bpb(
                    eval_runner.eval_step,
                    model,
                    dom_batches,
                    use_embedding_segments=use_emb_seg,
                    collect_coupling=True,
                )

            receipt["models"][label] = {
                "checkpoint_path": str(ckpt_path),
                "variant": cfg.variant,
                "depth_mode": cfg.depth_mode,
                "injection_mode": cfg.injection_mode,
                "loop_depth": int(cfg.loop_depth),
                "snippets": snippet_maps,
                "per_domain_stats": per_domain_stats,
                "probed_utc": _utc_now(),
            }
        finally:
            release_resource(eval_runner, device=device)
            del params_f32
            gc.collect()

        receipt["gradient_flow_diagnosis"] = _aggregate_exp3_grad_diagnosis(out_dir)
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)

    receipt["gradient_flow_diagnosis"] = _aggregate_exp3_grad_diagnosis(out_dir)
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Experiment 6: RQ5 Blackwell Flat Depth-1 2-D Decode Pareto & 3B VRAM Matrix
# ---------------------------------------------------------------------------


def _run_decode_2d_cpu_verification() -> dict[str, Any]:
    """$0.00 CPU verification of flat depth-1 conditional plans, causality, KV collapse & L2 residency."""
    plan1 = _d2.plan_decode_2d_graph(_d2.decode2d_1stage_gpu(r_max=4))
    plan2 = _d2.plan_decode_2d_graph(_d2.decode2d_2stage_gpu(r_max=4))

    st0 = _d2.Mamba2StageConfig(
        stage_idx=0, d_model=16, d_next=32, num_encoder_layers=1, num_decoder_layers=1, headdim=16, d_state=8, max_chunks=32
    )
    core = _d2.LoopedCoreConfig(
        d_model=32, num_layers=4, num_heads=4, num_kv_heads=1, head_dim=8, intermediate_size=48, r_max=3
    )
    tiny_cfg = _d2.Decode2DConfig(name="cpu_smoke_s1", stages=(st0,), core=core, vocab_size=64, max_seq_len=32)
    params = _d2.init_decode_2d_params_np(tiny_cfg, seed=104)
    byte_ids = np.array([10, 21, 32, 43, 54, 15, 26, 37, 48, 59], dtype=np.int32)
    causality = _d2.verify_decode_2d_causality_f64(tiny_cfg, params, byte_ids, cut_pos=5)

    r1_cfg = _d2.Decode2DConfig(
        name="cpu_smoke_s1_r1",
        stages=(st0,),
        core=replace(core, r_max=1, use_input_injection=False),
        vocab_size=64,
        max_seq_len=32,
    )
    r1_params = _d2.init_decode_2d_params_np(r1_cfg, seed=105)
    r1_equiv = _d2.verify_r1_matches_nonlooped_hnet_f64(r1_cfg, r1_params, byte_ids)

    return {
        "mode": "cpu_analytics_and_oracle",
        "stage1_plan": {
            "num_graph_stages": len(plan1.stages),
            "stage_kinds": [st.resolved_kind for st in plan1.stages],
            "max_conditional_depth": int(plan1.max_conditional_depth),
            "expected_parent_nodes": dict(plan1.expected_parent_nodes),
        },
        "stage2_plan": {
            "num_graph_stages": len(plan2.stages),
            "stage_kinds": [st.resolved_kind for st in plan2.stages],
            "max_conditional_depth": int(plan2.max_conditional_depth),
            "expected_parent_nodes": dict(plan2.expected_parent_nodes),
        },
        "causality_f64": causality,
        "r1_nonlooped_equivalence_f64": r1_equiv,
        "kv_collapse_table": _d2.kv_collapse_table_2d(),
        "l2_residency_table": _d2.plan_decode2d_l2_residency_table(),
    }


def run_exp6(
    *,
    out_dir: Path,
    device: str,
    target_name: str,
    cpu_smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["6"]
    receipt = load_or_init_receipt(
        receipt_path,
        resume=resume,
        default_doc={
            "experiment": "6",
            "title": "RQ5 Blackwell Flat Depth-1 IF+WHILE 2-D Decode Pareto Frontier & 3B VRAM Matrix",
            "device": device,
            "target_name": target_name,
            "decode_2d": None,
            "vram_3b_matrix": None,
        },
    )

    if not (resume and receipt.get("decode_2d") is not None):
        if device == "cuda":
            print(f"[exp6] RUN decode_2d GPU benchmark on {target_name} (stages=(1,2), r=(1,2,4,7), L=64)")
            receipt["decode_2d"] = _d2.run_decode_2d_benchmark(
                target_name=target_name,
                stages=(1, 2),
                r_values=(1, 2, 4, 7),
                seq_len=64,
                l2_pin=True,
                device="cuda",
            )
            _cuda_sync_if_needed("cuda")
            gc.collect()
        else:
            print("[exp6] RUN decode_2d $0.00 CPU plan + causality + KV/L2 analytics")
            receipt["decode_2d"] = _run_decode_2d_cpu_verification()
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)

    if not (resume and receipt.get("vram_3b_matrix") is not None):
        vram_variants = ("bpe_smol", "looped_hnet1_smol") if cpu_smoke else VARIANTS
        print(f"[exp6] RUN $0.00 CPU plan_vram_3b_matrix (variants={vram_variants})")
        receipt["vram_3b_matrix"] = plan_vram_3b_matrix(
            variants=vram_variants,
            optimizers=("adamw", "adamw_sr"),
            device="b200",
            batch_size=1,
        )
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)

    return receipt


# ---------------------------------------------------------------------------
# Round 107 v2 Experiments: Hardware Profile, Unconfounded EC v2, Combined
# Winning Recipe Factorial (3 seeds x 3,500 steps), enwik8 v2 & Algo OOD v2
# ---------------------------------------------------------------------------


def _spawn_parallel_shards(
    *,
    exp_key: str,
    run_id_groups: Sequence[Sequence[str]],
    workers: int,
    extra_cli_args: Sequence[str],
) -> None:
    """Launch ``workers`` isolated subprocesses running disjoint run-ID shards (safe CUDA context)."""
    non_empty = [list(g) for g in run_id_groups if g]
    if not non_empty:
        return
    # Round-robin balance groups into `min(workers, len(non_empty))` shards
    n_shards = min(max(1, int(workers)), len(non_empty))
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    for idx, grp in enumerate(non_empty):
        shards[idx % n_shards].extend(grp)

    procs: list[tuple[int, subprocess.Popen[str]]] = []
    script_path = str(Path(__file__).resolve())
    for sid, rids in enumerate(shards):
        cmd = [
            sys.executable,
            script_path,
            "--exp",
            exp_key,
            "--workers",
            "1",
            "--resume",
            "--only-runs",
            ",".join(rids),
            *extra_cli_args,
        ]
        print(f"[parallel/{exp_key}] SPAWN worker {sid}/{n_shards} ({len(rids)} runs): {rids}")
        procs.append((sid, subprocess.Popen(cmd)))

    failures: list[tuple[int, int]] = []
    for sid, p in procs:
        rc = p.wait()
        if rc != 0:
            failures.append((sid, rc))
    if failures:
        raise RuntimeError(f"Parallel worker(s) failed for --exp {exp_key}: {failures}")


def run_hw_prof(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
) -> dict[str, Any]:
    """Round 107 Hardware Track #5: exclusive-GPU timing, cache reuse, PDL A/B & kernel roofline."""
    receipt_path = out_dir / V2_RECEIPT_FILES["hw_prof"]
    n_warm = 1 if cpu_smoke else 10
    n_timed = 2 if cpu_smoke else 40
    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("bpe_smol", "bpe_smol", {}),
        ("hnet1_smol", "hnet1_smol", {}),
        ("looped_hnet1_r104_bptt", "looped_hnet1_smol", {"loop_depth": 4, "bptt_steps": None, "injection_mode": "huginn"}),
        (
            "looped_hnet1_r107_ec_v2",
            "looped_hnet1_smol",
            {"loop_depth": 4, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "injection_mode": "none", "core_lr_scale": 2.0},
        ),
        (
            "looped_hnet1_r107_tbptt_k1",
            "looped_hnet1_smol",
            {"loop_depth": 4, "depth_mode": "fixed", "bptt_steps": 1, "detach_prelude": True, "injection_mode": "none", "core_lr_scale": 2.0},
        ),
    ]

    profiles: dict[str, Any] = {}
    pdl_ab: dict[str, Any] = {"tested": False}

    for label, variant, ov in configs:
        cfg = make_experiment_config(variant, scale=scale, budget="iso_flop", cpu_smoke=cpu_smoke, steps=100, **ov)
        model = LoopedHNetSmolModel(cfg)
        sampler = PackedBatchSampler(
            train_corpus,
            batch_size=int(cfg.batch_size),
            seq_len=int(cfg.seq_len),
            bpe=(None if cfg.is_byte_level else bpe_mixed),
            seed=107,
            shuffle_docs=True,
        )
        use_emb = device == "cuda"
        packed = sampler.next_batch()
        t_prep0 = time.perf_counter()
        batch_np = model.prepare_batch_numpy(packed, use_embedding_segments=use_emb)
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        t_m0 = time.perf_counter()
        trainer = model.make_trainer(
            batch_size=int(cfg.batch_size),
            device=device,
            dtype=cfg.dtype,
            use_embedding_segments=use_emb,
            return_aux=True,
            micro_steps=1,
            master_weights=True,
            seed=0,
            name=f"hwprof_{label}",
        )
        make_trainer_s = time.perf_counter() - t_m0

        try:
            for _ in range(n_warm):
                trainer.step(batch_np)
            _cuda_sync_if_needed(device)
            t0 = time.perf_counter()
            for _ in range(n_timed):
                trainer.step(batch_np)
            _cuda_sync_if_needed(device)
            step_ms = (time.perf_counter() - t0) * 1000.0 / float(n_timed)

            t_ev0 = time.perf_counter()
            for _ in range(n_timed):
                trainer.eval_step(batch_np, return_aux=True)
            _cuda_sync_if_needed(device)
            eval_ms = (time.perf_counter() - t_ev0) * 1000.0 / float(n_timed)

            p_fresh = model.init_params(seed=1)
            t_rs0 = time.perf_counter()
            trainer.reset_weights(p_fresh, reset_optimizer=True, lr=float(cfg.peak_lr))
            _cuda_sync_if_needed(device)
            reset_ms = (time.perf_counter() - t_rs0) * 1000.0

            tr_sum = trainer.summary()
            bytes_per_step = int(packed.n_raw_bytes)
            profiles[label] = {
                "variant": variant,
                "params_total": int(cfg.parameter_count()),
                "mflops_per_byte": float(cfg.flops_per_byte()["mflops_per_byte"]),
                "make_trainer_s": round(make_trainer_s, 3),
                "reset_weights_ms": round(reset_ms, 3),
                "prepare_batch_ms": round(prep_ms, 3),
                "step_ms": round(step_ms, 3),
                "eval_step_ms": round(eval_ms, 3),
                "bytes_per_sec": round(bytes_per_step / max(step_ms / 1000.0, 1e-9), 2),
                "vram_mib": round(float(tr_sum["total_accounted_bytes"]) / float(1 << 20), 3),
                "slab_peak_mib": round(float(tr_sum["slab_peak_bytes"]) / float(1 << 20), 3),
                "graph_nodes": tr_sum.get("graph_nodes"),
            }
            print(
                f"[hw_prof] {label}: step={step_ms:.2f}ms eval={eval_ms:.2f}ms "
                f"reset={reset_ms:.1f}ms make={make_trainer_s:.2f}s slab={profiles[label]['slab_peak_mib']:.1f}MiB"
            )

            # Explicit PDL CUDAGraph.upgrade_pdl_edges() A/B on looped_hnet1_r107_ec_v2 (public API only!)
            if device == "cuda" and label == "looped_hnet1_r107_ec_v2" and trainer.runner is not None:
                import sleek

                grads = trainer.runner.grads()
                g_std = sleek.cuda.CUDAGraph()
                g_pdl = sleek.cuda.CUDAGraph()
                for g_obj, do_pdl in ((g_std, False), (g_pdl, True)):
                    saved_cnt = int(trainer.optimizer.step_count)
                    try:
                        with sleek.cuda.graph(g_obj, capture_error_mode="thread_local"):
                            trainer.runner.runner.run_eager()
                            trainer.optimizer.step(grads)
                    finally:
                        trainer.optimizer.step_count = saved_cnt
                    if do_pdl:
                        upgraded_edges = int(g_obj.upgrade_pdl_edges())
                    g_obj.upload()
                sleek.cuda.synchronize()
                for _ in range(n_warm):
                    g_std.replay()
                sleek.cuda.synchronize()
                t_g0 = time.perf_counter()
                for _ in range(n_timed):
                    g_std.replay()
                sleek.cuda.synchronize()
                std_ms = (time.perf_counter() - t_g0) * 1000.0 / float(n_timed)

                for _ in range(n_warm):
                    g_pdl.replay()
                sleek.cuda.synchronize()
                t_p0 = time.perf_counter()
                for _ in range(n_timed):
                    g_pdl.replay()
                sleek.cuda.synchronize()
                pdl_ms = (time.perf_counter() - t_p0) * 1000.0 / float(n_timed)

                pdl_ab = {
                    "tested": True,
                    "model": label,
                    "upgraded_pdl_edges": upgraded_edges,
                    "std_graph_ms": round(std_ms, 3),
                    "pdl_graph_ms": round(pdl_ms, 3),
                    "speedup_x": round(std_ms / max(pdl_ms, 1e-9), 4),
                    "delta_pct": round(100.0 * (pdl_ms - std_ms) / max(std_ms, 1e-9), 2),
                }
                print(
                    f"[hw_prof] PDL A/B ({label}): std={std_ms:.3f}ms pdl={pdl_ms:.3f}ms "
                    f"edges={upgraded_edges} delta={pdl_ab['delta_pct']:+.2f}%"
                )
        finally:
            release_resource(trainer, device=device)

    doc = {
        "experiment": "hw_prof",
        "title": "Round 107 Hardware Track #5: RTX 5070 Ti Timing, Cache Reuse & PDL A/B",
        "device": device,
        "scale": "tiny_ci" if cpu_smoke else scale,
        "profiles": profiles,
        "pdl_ab": pdl_ab,
        "updated_utc": _utc_now(),
    }
    atomic_write_json(receipt_path, doc)
    return doc


def run_exp2_v2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
    workers: int = 1,
    extra_cli_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Round 107 Fix #1: Unconfounded entropy_coupled_v2 + Residual-Bypass Attenuation study."""
    receipt_path = out_dir / V2_RECEIPT_FILES["2v2"]
    steps = (2 if cpu_smoke else 1500) if steps_override is None else int(steps_override)
    grad_steps = _grad_norm_schedule(steps, cpu_smoke=cpu_smoke)

    # All arms share the Round 104 winning core stabilization: 0+4x4+0, injection=none, core_lr_scale=2.0
    base_ov: dict[str, Any] = {
        "loop_depth": 4,
        "injection_mode": "none",
        "core_lr_scale": 2.0,
    }
    arms: list[tuple[str, dict[str, Any], float | None]] = [
        ("fixed_r4_bptt", {**base_ov, "depth_mode": "fixed", "bptt_steps": None}, None),
        ("fixed_r4_tbptt_k1", {**base_ov, "depth_mode": "fixed", "bptt_steps": 1, "detach_prelude": True}, None),
        ("ouro_strong_m05", {**base_ov, "depth_mode": "ouro", "mor_loss_weight": 0.05, "bptt_steps": None}, None),
        ("ec_v1_confounded", {**base_ov, "depth_mode": "entropy_coupled", "bptt_steps": None}, None),
        ("ec_v2_base", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None}, None),
        ("ec_v2_r10", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None}, 0.10),
        ("ec_v2_bypass050", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_bypass_scale": 0.50}, None),
        ("ec_v2_bypass025", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_bypass_scale": 0.25}, None),
        ("ec_v2_reslr025", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_proj_lr_scale": 0.25}, None),
        ("ec_v2_tbptt_k1", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": 1, "detach_prelude": True}, None),
        ("fixed_r4_reslr025_r35", {**base_ov, "depth_mode": "fixed", "bptt_steps": None, "residual_proj_lr_scale": 0.25}, 0.35),
        ("ec_v2_reslr025_r25", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_proj_lr_scale": 0.25}, 0.25),
        ("ec_v2_reslr025_r35", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_proj_lr_scale": 0.25}, 0.35),
        ("ec_v2_reslr025_r50", {**base_ov, "depth_mode": "entropy_coupled_v2", "bptt_steps": None, "residual_proj_lr_scale": 0.25}, 0.50),
    ]

    default_doc = {
        "experiment": "2v2",
        "title": "Round 107 Fix #1: Unconfounded entropy_coupled_v2 & Residual-Bypass Attenuation (r=4)",
        "scale": "tiny_ci" if cpu_smoke else scale,
        "device": device,
        "steps": steps,
        "grad_norm_steps": list(grad_steps),
        "arms": [a[0] for a in arms],
        "runs": {},
    }
    receipt = load_or_init_receipt(receipt_path, resume=resume, default_doc=default_doc)

    if workers > 1 and device == "cuda" and only_runs is None:
        pending_groups = [
            [f"exp2v2_{arm_name}"]
            for arm_name, _ov, _rw in arms
            if not (resume and f"exp2v2_{arm_name}" in receipt["runs"] and (ckpt_dir / f"exp2v2_{arm_name}.npz").exists())
        ]
        _spawn_parallel_shards(
            exp_key="2v2",
            run_id_groups=pending_groups,
            workers=workers,
            extra_cli_args=extra_cli_args,
        )
        return load_or_init_receipt(receipt_path, resume=True, default_doc=default_doc)

    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    for arm_name, ov, ratio_w in arms:
        run_id = f"exp2v2_{arm_name}"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"] and ckpt_path.exists():
            print(f"[exp2v2] RESUME skip {run_id}")
            continue

        cfg = make_experiment_config(
            "looped_hnet1_smol",
            scale=scale,
            budget="iso_flop",
            cpu_smoke=cpu_smoke,
            steps=steps,
            **ov,
        )
        if ratio_w is not None:
            cfg = _stage_ratio_loss_override(cfg, ratio_w)

        extra_evals = {
            dom: bundle.get_eval_batches_for_cfg(paired, cfg) for dom, paired in paired_domains.items()
        }
        print(
            f"[exp2v2] RUN {run_id} (depth={cfg.depth_mode}, bptt={cfg.bptt_steps}, "
            f"bypass={cfg.residual_bypass_scale}, reslr={cfg.residual_proj_lr_scale}, "
            f"ratio_w={cfg.stages[0].ratio_loss_weight}, steps={steps})"
        )
        rec, _ = run_training_job(
            run_id=run_id,
            experiment="2v2",
            cfg=cfg,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=extra_evals["mixed_val"],
            extra_eval_sets=extra_evals,
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            grad_norm_steps=grad_steps,
            collect_coupling_on_primary=True,
            save_ckpt_path=ckpt_path,
            ckpt_extra_meta={"arm_name": arm_name},
        )
        receipt = locked_update_receipt(
            receipt_path,
            default_doc=default_doc,
            updater=lambda d, rid=run_id, r=rec: d["runs"].__setitem__(rid, r),
        )
        mv = rec["eval"]["mixed_val"]
        s0 = mv.get("s0_router", {})
        dep = mv.get("depth", {})
        coup = mv.get("coupling", {})
        gnr = rec.get("grad_norm_summary", {}).get("final_grad_norm_ratios", {})
        print(
            f"[exp2v2] DONE {run_id}: bpb={mv['bpb']:.4f} F={s0.get('boundary_rate_F', 0.0):.4f} "
            f"ovf={s0.get('overflow_rate', 0.0):.3f} E[r]={dep.get('mean_expected_depth', 0.0):.2f} "
            f"spear={coup.get('spearman_len_depth', 0.0):+.3f} core/tot={gnr.get('core_over_total', 0.0):.3f}"
        )

    return receipt


def run_exp4_v2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    """Round 107 Fix #1b: Fast r_test in {1..12} extrapolation across all 2v2 checkpoints via runner reuse."""
    receipt_path = out_dir / V2_RECEIPT_FILES["4v2"]
    r_values = (1, 2, 4, 6) if cpu_smoke else (1, 2, 3, 4, 6, 8, 12)
    arm_names = (
        "exp2v2_fixed_r4_bptt",
        "exp2v2_fixed_r4_tbptt_k1",
        "exp2v2_ouro_strong_m05",
        "exp2v2_ec_v1_confounded",
        "exp2v2_ec_v2_base",
        "exp2v2_ec_v2_r10",
        "exp2v2_ec_v2_bypass050",
        "exp2v2_ec_v2_bypass025",
        "exp2v2_ec_v2_reslr025",
        "exp2v2_ec_v2_tbptt_k1",
        "exp2v2_fixed_r4_reslr025_r35",
        "exp2v2_ec_v2_reslr025_r25",
        "exp2v2_ec_v2_reslr025_r35",
        "exp2v2_ec_v2_reslr025_r50",
    )

    default_doc = {
        "experiment": "4v2",
        "title": "Round 107 Fix #1b: Test-Time Depth Extrapolation (r_test=1..12) across 2v2 Checkpoints",
        "scale": "tiny_ci" if cpu_smoke else scale,
        "device": device,
        "r_test_values": list(r_values),
        "missing_checkpoints": {},
        "sweeps": {},
        "perturbation_repair": {},
    }
    receipt = load_or_init_receipt(receipt_path, resume=resume, default_doc=default_doc)

    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }
    _pert_suite, pert_evals = bundle.get_perturbation_suite_and_batches()

    # Load metadata & group checkpoints by exact forward-graph topology key so ONE ForwardEvalRunner
    # per (topology, r_test) evaluates all matching checkpoints in milliseconds via load_params()!
    topo_groups: dict[tuple[Any, ...], list[tuple[str, Path, Any]]] = {}
    model_r_train: dict[str, int] = {}
    for label in arm_names:
        ckpt_path = ckpt_dir / f"{label}.npz"
        if not ckpt_path.exists():
            receipt["missing_checkpoints"][label] = str(ckpt_path)
            continue
        _p, meta = load_params_npz(ckpt_path)
        del _p
        base_cfg = config_from_init_dict(meta["config_init"])
        model_r_train[label] = int(base_cfg.effective_train_loop_depth)
        tkey = (
            base_cfg.variant,
            base_cfg.depth_mode,
            base_cfg.injection_mode,
            float(base_cfg.residual_bypass_scale),
            float(base_cfg.entropy_z_scale),
            int(base_cfg.effective_train_loop_depth),
            int(base_cfg.batch_size),
        )
        topo_groups.setdefault(tkey, []).append((label, ckpt_path, base_cfg))

    use_emb_seg = device == "cuda"
    for members in topo_groups.values():
        rep_cfg = members[0][2]
        rep_model = LoopedHNetSmolModel(rep_cfg)
        for r_val in r_values:
            pending = [
                (lbl, cpath, bcfg)
                for (lbl, cpath, bcfg) in members
                if (only_runs is None or f"{lbl}_r{r_val}" in only_runs or lbl in only_runs)
                and not (resume and f"{lbl}_r{r_val}" in receipt["sweeps"])
            ]
            if not pending:
                continue

            eval_model = rep_model.build_eval_model_with_depth(int(r_val), include_z_loss=False)
            first_params, _ = load_params_npz(pending[0][1])
            eval_runner = ForwardEvalRunner(
                eval_model,
                first_params,
                batch_size=int(eval_model.cfg.batch_size),
                device=device,
                dtype=eval_model.cfg.dtype,
                return_h_final=False,
            )
            try:
                for idx_m, (lbl, cpath, bcfg) in enumerate(pending):
                    sweep_key = f"{lbl}_r{r_val}"
                    t0 = time.perf_counter()
                    if idx_m > 0:
                        params_f32, _ = load_params_npz(cpath)
                        eval_runner.load_params(params_f32)
                        del params_f32
                    print(f"[exp4v2] EVAL {sweep_key} (reused_runner={idx_m > 0}, r_test={r_val})")
                    eval_map: dict[str, Any] = {}
                    for dom, paired in paired_domains.items():
                        batches = bundle.get_eval_batches_for_cfg(paired, eval_model.cfg)
                        eval_map[dom] = evaluate_batches_bpb(
                            eval_runner.eval_step, eval_model, batches, use_embedding_segments=use_emb_seg
                        )
                    for reg in PERTURBATION_REGIMES:
                        batches = bundle.get_eval_batches_for_cfg(pert_evals[reg], eval_model.cfg)
                        eval_map[f"pert_{reg}"] = evaluate_batches_bpb(
                            eval_runner.eval_step, eval_model, batches, use_embedding_segments=use_emb_seg
                        )
                    entry = {
                        "model": lbl,
                        "kind": "lm",
                        "r_train": int(bcfg.effective_train_loop_depth),
                        "r_test": int(r_val),
                        "depth_mode": eval_model.cfg.depth_mode,
                        "residual_bypass_scale": float(eval_model.cfg.residual_bypass_scale),
                        "eval_wall_s": round(time.perf_counter() - t0, 4),
                        "eval": eval_map,
                        "perturbations": _attach_perturbation_deltas(eval_map),
                        "contraction": eval_map["mixed_val"].get("contraction"),
                    }
                    receipt["sweeps"][sweep_key] = entry
                    receipt["perturbation_repair"] = _summarize_exp4_repair(
                        receipt["sweeps"], model_r_train, r_values
                    )
                    receipt["updated_utc"] = _utc_now()
                    atomic_write_json(receipt_path, receipt)
                    print(
                        f"[exp4v2] DONE {sweep_key}: mixed_bpb={eval_map['mixed_val']['bpb']:.4f} "
                        f"E[r]={eval_map['mixed_val'].get('depth', {}).get('mean_expected_depth', 0.0):.2f} "
                        f"wall={entry['eval_wall_s']:.2f}s"
                    )
            finally:
                release_resource(eval_runner, device=device)
                del first_params
                gc.collect()

    receipt["perturbation_repair"] = _summarize_exp4_repair(receipt["sweeps"], model_r_train, r_values)
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


def _resolve_v2_recipe(
    *,
    out_dir: Path,
    depth_mode: str | None,
    bptt_steps: int | None,
    bypass_scale: float | None,
    reslr_scale: float | None,
    ratio_weight: float | None,
) -> dict[str, Any]:
    """Resolve the combined Round 107 winning looped H-Net recipe from explicit args or 2v2 receipt."""
    recipe: dict[str, Any] = {
        "depth_mode": "entropy_coupled_v2",
        "injection_mode": "none",
        "core_lr_scale": 2.0,
        "bptt_steps": None,
        "detach_prelude": True,
        "residual_bypass_scale": 1.0,
        "residual_proj_lr_scale": 1.0,
        "ratio_loss_weight": 0.03,
        "source": "default",
    }
    p2v2 = out_dir / V2_RECEIPT_FILES["2v2"]
    if p2v2.exists():
        doc = json.loads(p2v2.read_text(encoding="utf-8"))
        # Auto-pick best clean (overflow <= 0.10, F <= 0.22) ec_v2 or fixed arm by mixed_val BPB
        best_bpb = float("inf")
        best_rid: str | None = None
        best_rec: dict[str, Any] | None = None
        for rid, rec in doc.get("runs", {}).items():
            if not rid.startswith(("exp2v2_ec_v2_", "exp2v2_fixed_r4_")):
                continue
            mv = rec.get("eval", {}).get("mixed_val", {})
            bpb = mv.get("bpb")
            s0 = mv.get("s0_router", {})
            ovf = float(s0.get("overflow_rate", 0.0))
            f_rate = float(s0.get("boundary_rate_F", 0.167))
            if bpb is not None and ovf <= 0.10 and f_rate <= 0.22 and float(bpb) < best_bpb:
                best_bpb = float(bpb)
                best_rid = rid
                best_rec = rec
        if best_rec is not None and best_rid is not None:
            cs = best_rec["config_summary"]
            recipe.update(
                {
                    "depth_mode": str(cs["depth_mode"]),
                    "bptt_steps": cs["bptt_steps"],
                    "detach_prelude": bool(cs["detach_prelude"]),
                    "residual_bypass_scale": float(cs.get("residual_bypass_scale", 1.0)),
                    "residual_proj_lr_scale": float(cs.get("residual_proj_lr_scale", 1.0)),
                    "ratio_loss_weight": float(cs.get("ratio_loss_weight", 0.03)),
                    "source": f"auto_2v2:{best_rid} (bpb={best_bpb:.4f})",
                }
            )
    if depth_mode is not None:
        recipe["depth_mode"] = str(depth_mode)
        recipe["source"] = "cli_override"
    if bptt_steps is not None:
        recipe["bptt_steps"] = None if int(bptt_steps) <= 0 else int(bptt_steps)
        recipe["source"] = "cli_override"
    if bypass_scale is not None:
        recipe["residual_bypass_scale"] = float(bypass_scale)
        recipe["source"] = "cli_override"
    if reslr_scale is not None:
        recipe["residual_proj_lr_scale"] = float(reslr_scale)
        recipe["source"] = "cli_override"
    if ratio_weight is not None:
        recipe["ratio_loss_weight"] = float(ratio_weight)
        recipe["source"] = "cli_override"
    return recipe


def _apply_v2_recipe_to_variant(
    variant: str,
    *,
    scale: str,
    budget: str,
    cpu_smoke: bool,
    steps: int,
    recipe: Mapping[str, Any],
    extra_ov: Mapping[str, Any] | None = None,
) -> Any:
    ov: dict[str, Any] = {}
    if variant in ("looped_hnet1_smol", "looped_hnet2_smol"):
        ov.update(
            {
                "depth_mode": str(recipe["depth_mode"]),
                "injection_mode": str(recipe["injection_mode"]),
                "core_lr_scale": float(recipe["core_lr_scale"]),
                "bptt_steps": recipe["bptt_steps"],
                "detach_prelude": bool(recipe["detach_prelude"]),
                "residual_bypass_scale": float(recipe["residual_bypass_scale"]),
                "residual_proj_lr_scale": float(recipe["residual_proj_lr_scale"]),
            }
        )
    elif variant == "looped_bpe_smol":
        ov.update(
            {
                "depth_mode": "fixed",
                "injection_mode": str(recipe["injection_mode"]),
                "core_lr_scale": float(recipe["core_lr_scale"]),
                "bptt_steps": None,
                "detach_prelude": False,
            }
        )
    if extra_ov:
        ov.update(extra_ov)
    cfg = make_experiment_config(variant, scale=scale, budget=budget, cpu_smoke=cpu_smoke, steps=steps, **ov)
    if variant in ("looped_hnet1_smol", "looped_hnet2_smol") and float(recipe.get("ratio_loss_weight", 0.03)) != 0.03:
        cfg = _stage_ratio_loss_override(cfg, float(recipe["ratio_loss_weight"]))
    return cfg


def _summarize_exp1a_v2(runs: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    domains = ("mixed_val", "fineweb_val", "nemotron_code_val", "enwik8_val")
    out: dict[str, Any] = {}
    for variant in VARIANTS:
        recs = [runs[f"exp1av2_iso_flop_{variant}_s{s}"] for s in seeds if f"exp1av2_iso_flop_{variant}_s{s}" in runs]
        if not recs:
            continue
        dom_stats = {dom: _mean_std([r["eval"].get(dom, {}).get("bpb") for r in recs]) for dom in domains}
        pert_stats = {
            reg: {
                "bpb": _mean_std([r.get("perturbations", {}).get(reg, {}).get("bpb") for r in recs]),
                "delta_bpb": _mean_std([r.get("perturbations", {}).get(reg, {}).get("delta_bpb") for r in recs]),
            }
            for reg in PERTURBATION_REGIMES
        }
        out[variant] = {
            "num_seeds": len(recs),
            "params_total": recs[0]["params_total"],
            "mflops_per_byte": recs[0]["mflops_per_byte"],
            "vram_mib": _mean_std([r["vram_mib"] for r in recs]),
            "ms_per_step": _mean_std([r["ms_per_step"] for r in recs]),
            "bytes_per_sec": _mean_std([r["bytes_per_sec"] for r in recs]),
            "domains": dom_stats,
            "perturbations": pert_stats,
        }
    return out


def run_exp1a_v2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    seeds: Sequence[int],
    steps_override: int | None,
    only_runs: set[str] | None,
    recipe: Mapping[str, Any],
    workers: int = 1,
    extra_cli_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Round 107 Fix #2a: 3-seed x 3,500-step Iso-FLOP factorial with combined v2 recipe + Trainer reuse."""
    receipt_path = out_dir / V2_RECEIPT_FILES["1av2"]
    steps = (2 if cpu_smoke else 3500) if steps_override is None else int(steps_override)
    pert_suite, pert_evals = bundle.get_perturbation_suite_and_batches()

    default_doc = {
        "experiment": "1av2",
        "title": "Round 107 Fix #2a: Iso-FLOP Factorial with Combined v2 Recipe (3 Seeds x 3,500 Steps)",
        "scale": "tiny_ci" if cpu_smoke else scale,
        "device": device,
        "steps": steps,
        "seeds": list(seeds),
        "v2_recipe": dict(recipe),
        "iso_flop_budget_table": build_iso_budget_table("tiny_ci" if cpu_smoke else scale, budget="iso_flop"),
        "bpe_fragmentation": {
            reg: pert_suite["data"][reg].get("bpe_fragmentation") for reg in PERTURBATION_REGIMES
        },
        "runs": {},
        "summary": {},
    }
    receipt = load_or_init_receipt(receipt_path, resume=resume, default_doc=default_doc)

    # Shard by variant so each worker reuses ONE Trainer across all seeds of a variant via reset_weights()!
    if workers > 1 and device == "cuda" and only_runs is None:
        variant_groups: list[list[str]] = []
        for variant in VARIANTS:
            grp = [
                f"exp1av2_iso_flop_{variant}_s{s}"
                for s in seeds
                if not (
                    resume
                    and f"exp1av2_iso_flop_{variant}_s{s}" in receipt["runs"]
                    and (s != 0 or (ckpt_dir / f"exp1av2_iso_flop_{variant}_s{s}.npz").exists())
                )
            ]
            if grp:
                variant_groups.append(grp)
        _spawn_parallel_shards(
            exp_key="1av2",
            run_id_groups=variant_groups,
            workers=workers,
            extra_cli_args=extra_cli_args,
        )
        return locked_update_receipt(
            receipt_path,
            default_doc=default_doc,
            updater=lambda d: d.__setitem__("summary", _summarize_exp1a_v2(d["runs"], seeds)),
        )

    train_corpus = bundle.get_split("mixed", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    paired_domains = {
        "mixed_val": bundle.get_paired_eval("mixed", "val", bpe_key="mixed"),
        "fineweb_val": bundle.get_paired_eval("fineweb", "val", bpe_key="mixed"),
        "nemotron_code_val": bundle.get_paired_eval("nemotron_code", "val", bpe_key="mixed"),
        "enwik8_val": bundle.get_paired_eval("enwik8", "val", bpe_key="mixed"),
    }

    for variant in VARIANTS:
        pending_seeds = [
            int(s)
            for s in seeds
            if (only_runs is None or f"exp1av2_iso_flop_{variant}_s{s}" in only_runs)
            and not (
                resume
                and f"exp1av2_iso_flop_{variant}_s{s}" in receipt["runs"]
                and (int(s) != 0 or (ckpt_dir / f"exp1av2_iso_flop_{variant}_s{s}.npz").exists())
            )
        ]
        if not pending_seeds:
            continue

        cfg = _apply_v2_recipe_to_variant(
            variant, scale=scale, budget="iso_flop", cpu_smoke=cpu_smoke, steps=steps, recipe=recipe
        )
        extra_evals: dict[str, list[Any]] = {
            dom: bundle.get_eval_batches_for_cfg(paired, cfg) for dom, paired in paired_domains.items()
        }
        for reg in PERTURBATION_REGIMES:
            extra_evals[f"pert_{reg}"] = bundle.get_eval_batches_for_cfg(pert_evals[reg], cfg)

        cached_trainer: Any = None
        try:
            for s in pending_seeds:
                run_id = f"exp1av2_iso_flop_{variant}_s{s}"
                ckpt_path = (ckpt_dir / f"{run_id}.npz") if s == 0 else None
                t_box: list[Any] = []
                print(
                    f"[exp1av2] RUN {run_id} (params={cfg.parameter_count():,}, steps={steps}, "
                    f"reused_trainer={cached_trainer is not None})"
                )
                rec, _ = run_training_job(
                    run_id=run_id,
                    experiment="1av2",
                    cfg=cfg,
                    budget="iso_flop",
                    seed=s,
                    train_corpus=train_corpus,
                    bpe=bpe_mixed,
                    primary_val_batches=extra_evals["mixed_val"],
                    extra_eval_sets=extra_evals,
                    device=device,
                    cpu_smoke=cpu_smoke,
                    steps=steps,
                    collect_coupling_on_primary=(s == 0 and cfg.is_hierarchical),
                    save_ckpt_path=ckpt_path,
                    reuse_trainer=cached_trainer,
                    keep_trainer_open=True,
                    out_trainer_box=t_box,
                )
                if cached_trainer is None and t_box:
                    cached_trainer = t_box[0]
                rec["perturbations"] = _attach_perturbation_deltas(rec["eval"])
                receipt = locked_update_receipt(
                    receipt_path,
                    default_doc=default_doc,
                    updater=lambda d, rid=run_id, r=rec: (
                        d["runs"].__setitem__(rid, r),
                        d.__setitem__("summary", _summarize_exp1a_v2(d["runs"], seeds)),
                    ),
                )
                print(
                    f"[exp1av2] DONE {run_id}: mixed_val_bpb={rec['eval']['mixed_val']['bpb']:.4f} "
                    f"wall={rec['wall_time_s']:.2f}s ms/step={rec['ms_per_step']:.2f}"
                )
        finally:
            release_resource(cached_trainer, device=device)

    return receipt


def run_exp1b_v2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
    recipe: Mapping[str, Any],
) -> dict[str, Any]:
    """Round 107 Fix #2b: Canonical enwik8 (3,500 steps, exclusive Iso-Wall-Clock & Iso-FLOP) with v2 recipe."""
    receipt_path = out_dir / V2_RECEIPT_FILES["1bv2"]
    steps = (2 if cpu_smoke else 3500) if steps_override is None else int(steps_override)
    variants_1b = ("bpe_smol", "looped_bpe_smol", "hnet1_smol", "looped_hnet1_smol", "looped_hnet2_smol")

    default_doc = {
        "experiment": "1bv2",
        "title": "Round 107 Fix #2b: Canonical enwik8 with Combined v2 Recipe (3,500 Steps, Iso-FLOP & Iso-Wall-Clock)",
        "scale": "tiny_ci" if cpu_smoke else scale,
        "device": device,
        "steps": steps,
        "v2_recipe": dict(recipe),
        "variants": list(variants_1b),
        "runs": {},
        "iso_wall_clock": {},
    }
    receipt = load_or_init_receipt(receipt_path, resume=resume, default_doc=default_doc)

    train_corpus = bundle.get_split("enwik8", "train")
    bpe_enwik8 = bundle.get_bpe("enwik8")
    paired_val = bundle.get_paired_eval("enwik8", "val", bpe_key="enwik8")
    paired_test = bundle.get_paired_eval("enwik8", "test", bpe_key="enwik8")
    enwik8_bpt = float(paired_val["stats"]["bytes_per_token"])

    for variant in variants_1b:
        run_id = f"exp1bv2_enwik8_{variant}_s0"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"]:
            print(f"[exp1bv2] RESUME skip {run_id}")
            continue

        extra_ov = {"bpe_bytes_per_token": enwik8_bpt} if variant in ("bpe_smol", "looped_bpe_smol") else None
        cfg = _apply_v2_recipe_to_variant(
            variant,
            scale=scale,
            budget="iso_flop",
            cpu_smoke=cpu_smoke,
            steps=steps,
            recipe=recipe,
            extra_ov=extra_ov,
        )
        val_batches = bundle.get_eval_batches_for_cfg(paired_val, cfg)
        test_batches = bundle.get_eval_batches_for_cfg(paired_test, cfg)

        print(f"[exp1bv2] RUN {run_id} (params={cfg.parameter_count():,}, steps={steps})")
        rec, _ = run_training_job(
            run_id=run_id,
            experiment="1bv2",
            cfg=cfg,
            budget="iso_flop",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_enwik8,
            primary_val_batches=val_batches,
            extra_eval_sets={"enwik8_val": val_batches, "enwik8_test": test_batches},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            save_ckpt_path=ckpt_path,
        )
        receipt["runs"][run_id] = rec
        receipt["iso_wall_clock"] = _compute_iso_wall_clock_table(receipt["runs"])
        receipt["updated_utc"] = _utc_now()
        atomic_write_json(receipt_path, receipt)
        print(
            f"[exp1bv2] DONE {run_id}: val_bpb={rec['eval']['enwik8_val']['bpb']:.4f} "
            f"test_bpb={rec['eval']['enwik8_test']['bpb']:.4f} ms/step={rec['ms_per_step']:.2f}"
        )

    receipt["iso_wall_clock"] = _compute_iso_wall_clock_table(receipt["runs"])
    receipt["updated_utc"] = _utc_now()
    atomic_write_json(receipt_path, receipt)
    return receipt


def run_exp1c_v2(
    *,
    bundle: CorpusBundle,
    out_dir: Path,
    ckpt_dir: Path,
    device: str,
    scale: str,
    cpu_smoke: bool,
    resume: bool,
    steps_override: int | None,
    only_runs: set[str] | None,
    recipe: Mapping[str, Any],
    workers: int = 1,
    extra_cli_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Round 107 Fix #4: Algorithmic OOD generalisation with v2 recipe, RoPE jitter & r_test=1..12 sweep."""
    receipt_path = out_dir / V2_RECEIPT_FILES["1cv2"]
    steps = (2 if cpu_smoke else 3000) if steps_override is None else int(steps_override)
    r_sweep = (1, 4, 6) if cpu_smoke else (1, 2, 4, 6, 8, 12)

    arms: list[tuple[str, str, dict[str, Any], bool]] = [
        ("bpe_smol", "bpe_smol", {}, False),
        ("hnet1_smol", "hnet1_smol", {}, False),
        ("looped_hnet1_v2", "looped_hnet1_smol", {"loop_depth": 4}, True),
        ("looped_hnet1_v2_jitter", "looped_hnet1_smol", {"loop_depth": 4, "rope_pos_jitter": 128}, True),
        ("looped_bpe_v2_jitter", "looped_bpe_smol", {"loop_depth": 4, "rope_pos_jitter": 64}, True),
    ]

    default_doc = {
        "experiment": "1cv2",
        "title": "Round 107 Fix #4: Algorithmic OOD Generalisation + RoPE Jitter + r_test=1..12 Sweep",
        "scale": "tiny_ci" if cpu_smoke else scale,
        "device": device,
        "steps": steps,
        "v2_recipe": dict(recipe),
        "r_test_values": list(r_sweep),
        "tasks": list(ALGO_TASKS),
        "runs": {},
    }
    receipt = load_or_init_receipt(receipt_path, resume=resume, default_doc=default_doc)

    if workers > 1 and device == "cuda" and only_runs is None:
        pending_groups = [
            [f"exp1cv2_{arm_name}"]
            for arm_name, _v, _ov, _sw in arms
            if not (resume and f"exp1cv2_{arm_name}" in receipt["runs"] and (ckpt_dir / f"exp1cv2_{arm_name}.npz").exists())
        ]
        _spawn_parallel_shards(
            exp_key="1cv2",
            run_id_groups=pending_groups,
            workers=workers,
            extra_cli_args=extra_cli_args,
        )
        return load_or_init_receipt(receipt_path, resume=True, default_doc=default_doc)

    train_corpus = bundle.get_split("algorithmic", "train")
    bpe_mixed = bundle.get_bpe("mixed")
    algo_suite = bundle.get_algorithmic_eval_suite()

    for arm_name, variant, extra_ov, do_r_sweep in arms:
        run_id = f"exp1cv2_{arm_name}"
        if only_runs is not None and run_id not in only_runs:
            continue
        ckpt_path = ckpt_dir / f"{run_id}.npz"
        if resume and run_id in receipt["runs"] and ckpt_path.exists():
            print(f"[exp1cv2] RESUME skip {run_id}")
            continue

        cfg = _apply_v2_recipe_to_variant(
            variant,
            scale=scale,
            budget="iso_param",
            cpu_smoke=cpu_smoke,
            steps=steps,
            recipe=recipe,
            extra_ov=extra_ov,
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        id_all_batches = algo_suite["splits"]["id"]["all"][b_key]
        ood_all_batches = algo_suite["splits"]["ood"]["all"][b_key]

        print(
            f"[exp1cv2] RUN {run_id} (params={cfg.parameter_count():,}, r={cfg.loop_depth}, "
            f"depth={cfg.depth_mode}, jitter={cfg.rope_pos_jitter}, steps={steps})"
        )
        rec, final_params = run_training_job(
            run_id=run_id,
            experiment="1cv2",
            cfg=cfg,
            budget="iso_param",
            seed=0,
            train_corpus=train_corpus,
            bpe=bpe_mixed,
            primary_val_batches=id_all_batches,
            extra_eval_sets={"id_full_doc": id_all_batches, "ood_full_doc": ood_all_batches},
            device=device,
            cpu_smoke=cpu_smoke,
            steps=steps,
            save_ckpt_path=ckpt_path,
            ckpt_extra_meta={"arm_name": arm_name, "algorithmic": True},
            return_final_params=True,
        )
        assert final_params is not None
        base_model = LoopedHNetSmolModel(cfg)
        rec["algorithmic_eval"] = evaluate_algorithmic_model(
            base_model,
            final_params,
            algo_suite,
            device=device,
            dtype=cfg.dtype,
            batch_size=int(cfg.batch_size),
        )
        if do_r_sweep:
            r_evals: dict[str, Any] = {}
            for rv in r_sweep:
                if int(rv) == int(cfg.loop_depth):
                    r_evals[f"r{rv}"] = rec["algorithmic_eval"]
                    continue
                em = base_model.build_eval_model_with_depth(int(rv), include_z_loss=False)
                r_evals[f"r{rv}"] = evaluate_algorithmic_model(
                    em,
                    final_params,
                    algo_suite,
                    device=device,
                    dtype=em.cfg.dtype,
                    batch_size=int(em.cfg.batch_size),
                )
                id_r = r_evals[f"r{rv}"]["splits"]["id"]["all"]
                ood_r = r_evals[f"r{rv}"]["splits"]["ood"]["all"]
                print(
                    f"[exp1cv2]   {run_id} r_test={rv}: ID bpb={id_r['answer_bpb']} EM={id_r['teacher_forced_exact_match']:.3f} | "
                    f"OOD bpb={ood_r['answer_bpb']} EM={ood_r['teacher_forced_exact_match']:.3f}"
                )
            rec["r_test_sweep"] = r_evals
        del final_params
        gc.collect()

        receipt = locked_update_receipt(
            receipt_path,
            default_doc=default_doc,
            updater=lambda d, rid=run_id, r=rec: d["runs"].__setitem__(rid, r),
        )
        id_m = rec["algorithmic_eval"]["splits"]["id"]["all"]
        ood_m = rec["algorithmic_eval"]["splits"]["ood"]["all"]
        print(
            f"[exp1cv2] DONE {run_id}: ID ans_bpb={id_m['answer_bpb']} EM={id_m['teacher_forced_exact_match']:.3f} | "
            f"OOD ans_bpb={ood_m['answer_bpb']} EM={ood_m['teacher_forced_exact_match']:.3f}"
        )

    return receipt


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Orchestration Entry Point
# ---------------------------------------------------------------------------


def _parse_exp_list(raw: str) -> list[str]:
    tok = raw.strip().lower()
    if tok == "all":
        return list(ALL_EXPS)
    if tok == "v2":
        return list(V2_EXPS)
    chosen = [p.strip().lower() for p in tok.split(",") if p.strip()]
    invalid = [c for c in chosen if c not in VALID_EXPS]
    if invalid:
        raise ValueError(f"Unknown --exp target(s) {invalid}; expected 'all', 'v2', or subset of {VALID_EXPS}")
    return chosen


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 104 Looped H-Net Smol modular, resumable, zero-PyTorch experiment harness."
    )
    p.add_argument(
        "--exp",
        type=str,
        default="all",
        help="Experiment target: 1a | 1b | 1c | 2 | 3 | 4 | 5 | 6 | all (comma-separated allowed).",
    )
    p.add_argument(
        "--device",
        type=str,
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device (forced to 'cpu' when --cpu-smoke is passed).",
    )
    p.add_argument(
        "--scale",
        type=str,
        choices=("rtx_20m", "b200_60m", "tiny_ci"),
        default="rtx_20m",
        help="Model scale preset (forced to 'tiny_ci' when --cpu-smoke is passed).",
    )
    p.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Fast $0.00 CPU end-to-end smoke mode (tiny_ci FP32, tiny steps/evals, isolated ckpts).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip any run ID already recorded in its JSON receipt (atomic resume).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for per-experiment JSON receipts and merged results_rtx5070ti.json.",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Directory for .npz checkpoints outside git (default: /data/agent/sleek/dl/r104_checkpoints, "
        "or <out-dir>/checkpoints under --cpu-smoke).",
    )
    p.add_argument(
        "--corpora-dir",
        type=Path,
        default=DEFAULT_CORPORA_DIR,
        help="Prepared Round 104 corpora directory.",
    )
    p.add_argument(
        "--target-name",
        type=str,
        default=None,
        help="Hardware label for Exp 6 & merged receipt (default: RTX5070TI on cuda, CPU_SMOKE on cpu).",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for Exp 1a (default: '0,1' on GPU, '0' under --cpu-smoke).",
    )
    p.add_argument(
        "--eval-batches",
        type=int,
        default=None,
        help="Held-out eval batches per domain (default: 16 on GPU = 131,072 B; 2 under --cpu-smoke).",
    )
    p.add_argument(
        "--steps-override",
        type=int,
        default=None,
        help="Optional global training step count override (useful for quick GPU wave checks).",
    )
    p.add_argument(
        "--only-runs",
        type=str,
        default=None,
        help="Optional comma-separated run_id allow-list for targeted wave execution.",
    )
    p.add_argument(
        "--exp3-sub",
        type=str,
        default=None,
        help="Optional comma-separated subset of Exp 3 sub-ablations (3a,3b,3c,3d,3e,3f).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent GPU worker processes for non-timed v2 sweeps (use 1 for timed/perf runs).",
    )
    p.add_argument("--v2-depth-mode", type=str, default=None, help="Override v2 recipe depth_mode.")
    p.add_argument("--v2-bptt-steps", type=int, default=None, help="Override v2 recipe bptt_steps (0 = full BPTT).")
    p.add_argument("--v2-bypass-scale", type=float, default=None, help="Override v2 recipe residual_bypass_scale.")
    p.add_argument("--v2-reslr-scale", type=float, default=None, help="Override v2 recipe residual_proj_lr_scale.")
    p.add_argument("--v2-ratio-weight", type=float, default=None, help="Override v2 recipe stage-0 ratio_loss_weight.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    exp_list = _parse_exp_list(args.exp)
    cpu_smoke = bool(args.cpu_smoke)
    device = "cpu" if cpu_smoke else str(args.device)
    scale = "tiny_ci" if cpu_smoke else str(args.scale)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.ckpt_dir is not None:
        ckpt_dir = Path(args.ckpt_dir).resolve()
    elif cpu_smoke:
        ckpt_dir = out_dir / "checkpoints"
    elif all(e in V2_EXPS for e in exp_list):
        ckpt_dir = DEFAULT_R107_CKPT_DIR
    else:
        ckpt_dir = DEFAULT_CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    target_name = (
        str(args.target_name)
        if args.target_name is not None
        else ("CPU_SMOKE" if device == "cpu" else "RTX5070TI")
    )
    if args.seeds is not None:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    elif all(e in V2_EXPS for e in exp_list):
        seeds = (0,) if cpu_smoke else (0, 1, 2)
    else:
        seeds = (0,) if cpu_smoke else (0, 1)

    eval_batches = int(args.eval_batches) if args.eval_batches is not None else (2 if cpu_smoke else 16)
    only_runs = (
        {s.strip() for s in args.only_runs.split(",") if s.strip()} if args.only_runs else None
    )
    exp3_sub = (
        {s.strip().lower() for s in args.exp3_sub.split(",") if s.strip()} if args.exp3_sub else None
    )
    workers = max(1, int(args.workers))
    worker_cli: list[str] = [
        "--device",
        device,
        "--scale",
        scale,
        "--out-dir",
        str(out_dir),
        "--ckpt-dir",
        str(ckpt_dir),
        "--corpora-dir",
        str(args.corpora_dir),
        "--target-name",
        target_name,
        "--seeds",
        ",".join(str(s) for s in seeds),
        "--eval-batches",
        str(eval_batches),
    ]
    if args.steps_override is not None:
        worker_cli.extend(["--steps-override", str(args.steps_override)])
    if args.v2_depth_mode is not None:
        worker_cli.extend(["--v2-depth-mode", str(args.v2_depth_mode)])
    if args.v2_bptt_steps is not None:
        worker_cli.extend(["--v2-bptt-steps", str(args.v2_bptt_steps)])
    if args.v2_bypass_scale is not None:
        worker_cli.extend(["--v2-bypass-scale", str(args.v2_bypass_scale)])
    if args.v2_reslr_scale is not None:
        worker_cli.extend(["--v2-reslr-scale", str(args.v2_reslr_scale)])
    if args.v2_ratio_weight is not None:
        worker_cli.extend(["--v2-ratio-weight", str(args.v2_ratio_weight)])

    ref_byte = make_experiment_config(
        "looped_hnet1_smol", scale=scale, budget="iso_param", cpu_smoke=cpu_smoke, steps=4
    )
    ref_bpe = make_experiment_config(
        "bpe_smol", scale=scale, budget="iso_param", cpu_smoke=cpu_smoke, steps=4
    )
    bundle = CorpusBundle(
        corpora_dir=Path(args.corpora_dir),
        scale=scale,
        cpu_smoke=cpu_smoke,
        batch_size=int(ref_byte.batch_size),
        seq_len_byte=int(ref_byte.seq_len),
        seq_len_bpe=int(ref_bpe.seq_len),
        eval_batches=eval_batches,
    )

    t_all = time.perf_counter()
    print(
        f"=== Round 104 Looped H-Net Smol Harness | exps={exp_list} | device={device} | "
        f"scale={scale} | cpu_smoke={cpu_smoke} | resume={args.resume} ==="
    )
    print(f"    out_dir={out_dir} | ckpt_dir={ckpt_dir}")

    for exp_key in exp_list:
        if exp_key == "1a":
            run_exp1a(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                seeds=seeds,
                steps_override=args.steps_override,
                only_runs=only_runs,
            )
        elif exp_key == "1b":
            run_exp1b(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
            )
        elif exp_key == "1c":
            run_exp1c(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
            )
        elif exp_key == "2":
            run_exp2(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
            )
        elif exp_key == "3":
            run_exp3(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
                sub_filter=exp3_sub,
            )
        elif exp_key == "4":
            run_exp4(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
            )
        elif exp_key == "5":
            run_exp5(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                only_runs=only_runs,
            )
        elif exp_key == "6":
            run_exp6(
                out_dir=out_dir,
                device=device,
                target_name=target_name,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
            )
        elif exp_key == "hw_prof":
            run_hw_prof(
                bundle=bundle,
                out_dir=out_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
            )
        elif exp_key == "2v2":
            run_exp2_v2(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                steps_override=args.steps_override,
                only_runs=only_runs,
                workers=workers,
                extra_cli_args=worker_cli,
            )
        elif exp_key == "4v2":
            run_exp4_v2(
                bundle=bundle,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                scale=scale,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                only_runs=only_runs,
            )
        elif exp_key in ("1av2", "1bv2", "1cv2"):
            recipe = _resolve_v2_recipe(
                out_dir=out_dir,
                depth_mode=args.v2_depth_mode,
                bptt_steps=args.v2_bptt_steps,
                bypass_scale=args.v2_bypass_scale,
                reslr_scale=args.v2_reslr_scale,
                ratio_weight=args.v2_ratio_weight,
            )
            print(f"[v2_recipe] resolved ({recipe['source']}): {recipe}")
            if exp_key == "1av2":
                run_exp1a_v2(
                    bundle=bundle,
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    device=device,
                    scale=scale,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                    seeds=seeds,
                    steps_override=args.steps_override,
                    only_runs=only_runs,
                    recipe=recipe,
                    workers=workers,
                    extra_cli_args=worker_cli,
                )
            elif exp_key == "1bv2":
                run_exp1b_v2(
                    bundle=bundle,
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    device=device,
                    scale=scale,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                    steps_override=args.steps_override,
                    only_runs=only_runs,
                    recipe=recipe,
                )
            elif exp_key == "1cv2":
                run_exp1c_v2(
                    bundle=bundle,
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    device=device,
                    scale=scale,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                    steps_override=args.steps_override,
                    only_runs=only_runs,
                    recipe=recipe,
                    workers=workers,
                    extra_cli_args=worker_cli,
                )

        if exp_key in ALL_EXPS:
            merged_path = rebuild_merged_receipt(out_dir, target_name=target_name, device=device, scale=scale)
            print(f"[merged] updated {merged_path}")

    print(f"=== Completed {exp_list} in {time.perf_counter() - t_all:.2f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
