# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell **H-Net Smol** Model Composition, Sibling Bridge & 3B VRAM Planner.

Cleanly composes:
  1. Frozen Round 103/104 ``CoreBlockProtocol``, ``CoreSpec``, ``CoreStepState``,
     ``DenseSmolCore``, and ``LoopedSmolCore`` from ``sleek-experiments/looped-smol/``.
  2. Recursive 1-stage & 2-stage ``HNetModel``, ``RoutingModule``, ``ChunkLayer``,
     ``DeChunkLayer``, ``dynamic_doc_attention``, and ``mamba2_block_forward`` from
     ``sleek-experiments/hnet-repro/``.
  3. Native Track 1 ``ag.AdamW(..., param_lr_scales=..., param_wd_scales=...)`` with exact
     H-Net per-stage LR multipliers and Playbook/SSM zero-weight-decay masks.
  4. ``$0.00`` CPU ``plan_vram_matrix(...)`` via ``ag.Trainer.plan_memory(...)`` across
     ``proxy_135m``, ``proxy_360m``, and full ``SmolLM3-3B`` (``adamw`` vs ``adamw_sr`` on
     B200/B300), quantifying ``262.7M`` BPE embedding savings reallocated into byte Mamba-2 stages.

Hermetic Import Guarantee:
  Both sibling experiment directories contain top-level ``config.py`` and ``model.py`` files.
  This module loads all local and sibling modules via ``importlib.util.spec_from_file_location``
  under isolated ``sys.modules`` namespaces and atomically restores ``sys.modules`` on exit, so
  ``pytest`` across all of ``sleek-experiments`` NEVER suffers ``sys.modules["config"]`` shadowing.
"""
from __future__ import annotations

import contextlib
import importlib.util
import inspect
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import sleek.autograd as ag

# ---------------------------------------------------------------------------
# Hermetic Local & Sibling Module Loaders (ZERO sys.modules["config"] Collisions!)
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_EXPERIMENTS_DIR = _THIS_DIR.parent
_LOOPED_SMOL_DIR = _EXPERIMENTS_DIR / "looped-smol"
_HNET_REPRO_DIR = _EXPERIMENTS_DIR / "hnet-repro"

_TRANSIENT_SHORT_NAMES: tuple[str, ...] = (
    "config",
    "protocols",
    "model",
    "ptx_helpers",
    "mamba2_block",
    "dc",
    "hnet_model",
)


def _load_local_module(mod_name: str) -> ModuleType:
    """Load a module from ``hnet-smol/`` under a unique namespace without clobbering ``sys.modules``."""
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


@contextlib.contextmanager
def _isolated_short_names(names: Sequence[str]) -> Iterator[None]:
    """Temporarily isolate short top-level module names in ``sys.modules`` and restore atomically."""
    sentinel = object()
    saved: dict[str, Any] = {nm: sys.modules.get(nm, sentinel) for nm in names}
    try:
        yield
    finally:
        for nm, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(nm, None)
            else:
                sys.modules[nm] = prev


def _load_sibling_group(
    group_key: str,
    directory: Path,
    ordered_names: Sequence[str],
) -> dict[str, ModuleType]:
    """Load an ordered group of sibling modules with zero ``sys.modules`` pollution."""
    prefix = f"_hnet_smol_dep_{group_key}_"
    if all((prefix + nm) in sys.modules for nm in ordered_names):
        return {nm: sys.modules[prefix + nm] for nm in ordered_names}

    loaded: dict[str, ModuleType] = {}
    with _isolated_short_names(_TRANSIENT_SHORT_NAMES):
        for nm in ordered_names:
            ns_key = prefix + nm
            existing = sys.modules.get(ns_key)
            if existing is not None:
                mod = existing
            else:
                path = directory / f"{nm}.py"
                spec = importlib.util.spec_from_file_location(ns_key, path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not load sibling module {path}")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[ns_key] = mod
                sys.modules[nm] = mod
                spec.loader.exec_module(mod)
            sys.modules[nm] = mod
            loaded[nm] = mod
    return loaded


def load_looped_smol_modules() -> dict[str, ModuleType]:
    """Return hermetically loaded ``looped-smol`` modules (``protocols``, ``config``, ``model``)."""
    return _load_sibling_group("looped_smol", _LOOPED_SMOL_DIR, ("protocols", "config", "model"))


def load_hnet_repro_modules() -> dict[str, ModuleType]:
    """Return hermetically loaded ``hnet-repro`` modules (``config``, ``ptx_helpers``, ``mamba2_block``, ``dc``, ``hnet_model``)."""
    return _load_sibling_group(
        "hnet_repro",
        _HNET_REPRO_DIR,
        ("config", "ptx_helpers", "mamba2_block", "dc", "hnet_model"),
    )


_cfg_mod = _load_local_module("config")
HNetSmolConfig = _cfg_mod.HNetSmolConfig
Mamba2StageSpec = _cfg_mod.Mamba2StageSpec
SCALES = _cfg_mod.SCALES
VARIANTS = _cfg_mod.VARIANTS
get_preset = _cfg_mod.get_preset
get_scale_presets = _cfg_mod.get_scale_presets

_ls_mods = load_looped_smol_modules()
_ls_protocols = _ls_mods["protocols"]
_ls_config = _ls_mods["config"]
_ls_model = _ls_mods["model"]

CoreBlockProtocol = _ls_protocols.CoreBlockProtocol
CoreSpec = _ls_protocols.CoreSpec
CoreStepState = _ls_protocols.CoreStepState
LoopedSmolConfig = _ls_config.LoopedSmolConfig
DenseSmolCore = _ls_model.DenseSmolCore
LoopedSmolCore = _ls_model.LoopedSmolCore

_hr_mods = load_hnet_repro_modules()
_hr_config = _hr_mods["config"]
_hr_dc = _hr_mods["dc"]
_hr_mamba2 = _hr_mods["mamba2_block"]
_hr_model = _hr_mods["hnet_model"]

HNetConfig = _hr_config.HNetConfig
HNetMamba2Config = _hr_config.HNetMamba2Config
HNetStageConfig = _hr_config.HNetStageConfig
HNetTransformerConfig = _hr_config.HNetTransformerConfig
HNetModel = _hr_model.HNetModel
RoutingModule = _hr_dc.RoutingModule
ChunkLayer = _hr_dc.ChunkLayer
DeChunkLayer = _hr_dc.DeChunkLayer
dynamic_doc_attention = _hr_dc.dynamic_doc_attention
dynamic_doc_attention_f64 = _hr_dc.dynamic_doc_attention_f64
build_chunk_block_mask_numpy = _hr_dc.build_chunk_block_mask_numpy
hnet_ratio_loss = _hr_dc.hnet_ratio_loss
hnet_ratio_loss_numpy = _hr_dc.hnet_ratio_loss_numpy
mamba2_block_forward = _hr_mamba2.mamba2_block_forward
params_to_cuda = _hr_model.params_to_cuda
rope_f64 = _hr_model.rope_f64

__all__ = [
    "CoreBlockProtocol",
    "CoreSpec",
    "CoreStepState",
    "DenseSmolCore",
    "HNetSmolModel",
    "LoopedSmolConfig",
    "LoopedSmolCore",
    "SmolCoreHNetAdapter",
    "SmolDynamicDocCore",
    "build_looped_smol_core",
    "load_hnet_repro_modules",
    "load_looped_smol_modules",
    "params_to_cuda",
    "plan_vram_matrix",
    "to_hnet_config",
    "to_looped_smol_config",
]


# ---------------------------------------------------------------------------
# Config Bridge Helpers (HNetSmolConfig <-> LoopedSmolConfig & HNetConfig)
# ---------------------------------------------------------------------------


def to_looped_smol_config(
    cfg: HNetSmolConfig,
    *,
    loop_depth: int | None = None,
    bptt_steps: int | None = None,
    use_input_injection: bool | None = None,
    use_ouro_exit_gate: bool | None = None,
    checkpoint_core: bool | None = None,
) -> Any:
    """Convert ``HNetSmolConfig``'s coarse SmolLM3 Main Network spec into ``LoopedSmolConfig``."""
    eff_r = int(cfg.loop_depth) if loop_depth is None else int(loop_depth)
    eff_bptt = cfg.loop_bptt_steps if bptt_steps is None else bptt_steps
    eff_inj = (cfg.use_input_injection if eff_r > 1 else False) if use_input_injection is None else bool(use_input_injection)
    eff_ouro = cfg.use_ouro_exit_gate if use_ouro_exit_gate is None else bool(use_ouro_exit_gate)
    eff_ckpt = cfg.checkpoint_main_layers if checkpoint_core is None else bool(checkpoint_core)

    main_len = int(cfg.main_seq_len)
    return LoopedSmolConfig(
        name=f"{cfg.name}_smol_core",
        hidden_size=int(cfg.hidden_size),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=int(cfg.num_key_value_heads),
        intermediate_size=int(cfg.intermediate_size),
        vocab_size=int(cfg.vocab_size),
        num_prelude_layers=0,
        num_core_layers=int(cfg.num_hidden_layers),
        num_coda_layers=0,
        loop_depth=eff_r,
        bptt_steps=eff_bptt,
        max_position_embeddings=max(int(cfg.max_position_embeddings), main_len),
        seq_len=main_len,
        no_rope_layer_interval=int(cfg.no_rope_layer_interval),
        tie_word_embeddings=bool(cfg.tie_word_embeddings),
        use_doc_masking=bool(cfg.use_doc_masking),
        rms_norm_eps=float(cfg.rms_norm_eps),
        rope_theta=float(cfg.rope_theta),
        qk_norm=bool(cfg.qk_norm),
        z_loss_coeff=float(cfg.z_loss_coeff),
        no_weight_decay_on_embeddings=bool(cfg.no_weight_decay_on_embeddings),
        init_std=float(cfg.init_std),
        eos_token_id=int(cfg.eos_token_id),
        use_input_injection=eff_inj,
        use_ouro_exit_gate=eff_ouro,
        checkpoint_core=eff_ckpt,
        lr_schedule=cfg.lr_schedule,
        wsd_decay_style=cfg.wsd_decay_style,
        wsd_decay_fraction=float(cfg.wsd_decay_fraction),
        peak_lr=float(cfg.peak_lr),
        min_lr=float(cfg.min_lr),
        warmup_steps=int(cfg.warmup_steps),
        total_steps=int(cfg.total_steps),
        adam_beta1=float(cfg.adam_beta1),
        adam_beta2=float(cfg.adam_beta2),
        adam_eps=float(cfg.adam_eps),
        weight_decay=float(cfg.weight_decay),
        max_grad_norm=float(cfg.max_grad_norm),
        optimizer_mode=cfg.optimizer_mode,
        dtype=cfg.dtype,
    )


def build_looped_smol_core(
    cfg: HNetSmolConfig,
    *,
    loop_depth: int = 2,
    bptt_steps: int | None = None,
    use_input_injection: bool = True,
    use_ouro_exit_gate: bool = False,
    checkpoint_core: bool = False,
) -> Any:
    """Instantiate a real ``looped-smol.LoopedSmolCore`` matching ``cfg``'s Main Network geometry.

    Directly pluggable into ``HNetSmolModel(cfg, core=looped_core)`` (Round 104 ``LoopedHNetSmol``)!
    """
    ls_cfg = to_looped_smol_config(
        cfg,
        loop_depth=int(loop_depth),
        bptt_steps=bptt_steps,
        use_input_injection=use_input_injection,
        use_ouro_exit_gate=use_ouro_exit_gate,
        checkpoint_core=checkpoint_core,
    )
    return LoopedSmolCore(ls_cfg)


def to_hnet_config(cfg: HNetSmolConfig, *, use_dynamic_doc_mask: bool = True) -> Any:
    """Convert a hierarchical ``HNetSmolConfig`` (1-stage or 2-stage) into ``hnet-repro.HNetConfig``."""
    if not cfg.is_hierarchical:
        raise ValueError(f"to_hnet_config requires a hierarchical H-Net variant, got {cfg.variant!r}")
    stages: list[Any] = []
    for st in cfg.stages:
        m2 = HNetMamba2Config(
            d_model=int(st.d_model),
            d_state=int(st.d_state),
            d_conv=int(st.d_conv),
            expand=int(st.expand),
            headdim=int(st.headdim),
            ngroups=int(st.ngroups),
            chunk_size=int(st.chunk_size),
            rms_norm_eps=float(st.rms_norm_eps),
            init_std=float(st.init_std),
        )
        stages.append(
            HNetStageConfig(
                stage_idx=int(st.stage_idx),
                d_model=int(st.d_model),
                d_next=int(st.d_next),
                num_encoder_layers=int(st.num_encoder_layers),
                num_decoder_layers=int(st.num_decoder_layers),
                target_ratio=float(st.target_ratio),
                max_chunks=int(st.max_chunks),
                lr_multiplier=float(st.lr_multiplier),
                mamba2=m2,
                ratio_loss_weight=float(st.ratio_loss_weight),
                residual_proj_init=str(st.residual_proj_init),
                rms_norm_eps=float(st.rms_norm_eps),
                init_std=float(st.init_std),
            )
        )
    main_net = HNetTransformerConfig(
        d_model=int(cfg.hidden_size),
        num_layers=int(cfg.num_hidden_layers),
        num_heads=int(cfg.num_attention_heads),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(cfg.head_dim),
        intermediate_size=int(cfg.intermediate_size),
        rope_theta=float(cfg.rope_theta),
        rms_norm_eps=float(cfg.rms_norm_eps),
        no_rope_layer_interval=(None if cfg.no_rope_layer_interval == 0 else int(cfg.no_rope_layer_interval)),
        init_std=float(cfg.init_std),
    )
    return HNetConfig(
        name=cfg.name,
        seq_len=int(cfg.seq_len),
        stages=tuple(stages),
        main_net=main_net,
        main_lr_multiplier=float(cfg.main_lr_multiplier),
        vocab_size=int(cfg.vocab_size),
        tie_embeddings=bool(cfg.tie_word_embeddings),
        dtype=str(cfg.dtype),
        rms_norm_eps=float(cfg.rms_norm_eps),
        init_std=float(cfg.init_std),
        ste_mode=str(cfg.ste_mode),
        checkpoint_main_layers=bool(cfg.checkpoint_main_layers),
        use_dynamic_doc_mask=bool(use_dynamic_doc_mask),
    )


# ---------------------------------------------------------------------------
# CoreBlockProtocol Smol Core with Per-Layer Checkpointing & Dynamic Doc Mask
# ---------------------------------------------------------------------------


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _silu_f64(x: np.ndarray) -> np.ndarray:
    e = np.exp(-np.abs(x))
    inv = 1.0 / (1.0 + e)
    sig = np.where(x >= 0.0, inv, e * inv)
    return x * sig


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -88.0, 88.0)))


class SmolDynamicDocCore:
    """SmolLM3 ``3:1 RoPE:NoPE`` core strictly conforming to ``CoreBlockProtocol``.

    Identical parameter names, shapes, and math to ``looped-smol.DenseSmolCore``, adding:
      - Per-layer ``ag.region(..., recompute=True)`` activation checkpointing (critical for
        36-layer ``SmolLM3-3B`` static-slab VRAM planning).
      - Optional dynamic intra-document CSR ``BlockMask`` attention (``dc.dynamic_doc_attention``)
        skipping ``chunk_doc_id == -1`` padded tails and isolating packed multi-doc chunks.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        checkpoint_layers: bool = False,
        use_dynamic_doc_mask: bool = True,
    ) -> None:
        self.cfg = cfg.with_overrides(
            loop_depth=1,
            bptt_steps=None,
            use_input_injection=False,
            use_ouro_exit_gate=False,
        )
        self._inner = DenseSmolCore(self.cfg)
        self.checkpoint_layers = bool(checkpoint_layers)
        self.use_dynamic_doc_mask = bool(use_dynamic_doc_mask)

    @property
    def spec(self) -> Any:
        return self._inner.spec

    def param_specs(
        self,
        *,
        dtype: str = "float32",
        prefix: str = "core_",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        return self._inner.param_specs(dtype=dtype, prefix=prefix)

    def param_wd_scales(self, *, prefix: str = "core_") -> dict[str, float]:
        return self._inner.param_wd_scales(prefix=prefix)

    def init_params(self, *, seed: int = 0, prefix: str = "core_") -> dict[str, np.ndarray]:
        return self._inner.init_params(seed=seed, prefix=prefix)

    def _run_layer(
        self,
        x_2d: ag.Var,
        *,
        layer_idx: int,
        b_dim: int,
        s_dim: int,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None,
        rope_sin: ag.Var | None,
        block_mask: Any | None,
        doc_id: ag.Var | None,
        prefix: str,
    ) -> ag.Var:
        c = self.cfg
        lp = f"{prefix}l{layer_idx}_"
        hq = int(c.num_attention_heads)
        hkv = int(c.num_key_value_heads)
        dh = int(c.head_dim)
        m = b_dim * s_dim

        h = ag.rms_norm(x_2d, params[f"{lp}norm1"], eps=c.rms_norm_eps)
        q = ag.linear(h, params[f"{lp}wq"])
        k = ag.linear(h, params[f"{lp}wk"])
        v = ag.linear(h, params[f"{lp}wv"])

        if c.qk_norm:
            q = ag.reshape(
                ag.rms_norm(ag.reshape(q, (m * hq, dh)), params[f"{lp}q_norm"], eps=c.rms_norm_eps),
                (m, hq * dh),
            )
            k = ag.reshape(
                ag.rms_norm(ag.reshape(k, (m * hkv, dh)), params[f"{lp}k_norm"], eps=c.rms_norm_eps),
                (m, hkv * dh),
            )

        if self._inner.spec.layer_uses_rope(layer_idx):
            if rope_cos is None or rope_sin is None:
                raise ValueError(f"layer {lp!r} requires RoPE but rope_cos/rope_sin were None")
            q = ag.rope(q, rope_cos, rope_sin)
            k = ag.rope(k, rope_cos, rope_sin)

        q4 = ag.transpose(ag.reshape(q, (b_dim, s_dim, hq, dh)), 1, 2)
        k4 = ag.transpose(ag.reshape(k, (b_dim, s_dim, hkv, dh)), 1, 2)
        v4 = ag.transpose(ag.reshape(v, (b_dim, s_dim, hkv, dh)), 1, 2)

        if self.use_dynamic_doc_mask and doc_id is not None:
            attn_4d = dynamic_doc_attention(q4, k4, v4, doc_id, causal=True)
        elif block_mask is not None:
            attn_4d = ag.attention(q4, k4, v4, block_mask=block_mask)
        else:
            attn_4d = ag.attention(q4, k4, v4, causal=True)

        attn_2d = ag.reshape(ag.transpose(attn_4d, 1, 2), (m, hq * dh))
        x_2d = ag.add(x_2d, ag.linear(attn_2d, params[f"{lp}wo"]))

        h2 = ag.rms_norm(x_2d, params[f"{lp}norm2"], eps=c.rms_norm_eps)
        gate = ag.linear(h2, params[f"{lp}wgate"])
        up = ag.linear(h2, params[f"{lp}wup"])
        mlp_out = ag.linear(ag.swiglu(gate, up), params[f"{lp}wdown"])
        return ag.add(x_2d, mlp_out)

    def forward_train(
        self,
        h: ag.Var,
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
        doc_id: ag.Var | None = None,
    ) -> ag.Var:
        """Conforming ``CoreBlockProtocol.forward_train([B, S, D]) -> [B, S, D]`` (+ optional ``doc_id``)."""
        if h.ndim != 3:
            raise ValueError(f"SmolDynamicDocCore expects [B, S, D], got {h.shape}")
        b, s, d = (int(v) for v in h.shape)
        half = int(self.cfg.head_dim) // 2
        cos2 = ag.reshape(rope_cos, (b * s, half)) if (rope_cos is not None and rope_cos.ndim == 3) else rope_cos
        sin2 = ag.reshape(rope_sin, (b * s, half)) if (rope_sin is not None and rope_sin.ndim == 3) else rope_sin

        x_2d = ag.reshape(h, (b * s, d))
        for i in range(int(self.cfg.num_core_layers)):
            if self.checkpoint_layers:
                with ag.region(f"{prefix}l{i}", recompute=True):
                    x_2d = self._run_layer(
                        x_2d,
                        layer_idx=i,
                        b_dim=b,
                        s_dim=s,
                        params=params,
                        rope_cos=cos2,
                        rope_sin=sin2,
                        block_mask=block_mask,
                        doc_id=doc_id,
                        prefix=prefix,
                    )
            else:
                x_2d = self._run_layer(
                    x_2d,
                    layer_idx=i,
                    b_dim=b,
                    s_dim=s,
                    params=params,
                    rope_cos=cos2,
                    rope_sin=sin2,
                    block_mask=block_mask,
                    doc_id=doc_id,
                    prefix=prefix,
                )
        return ag.reshape(x_2d, (b, s, d))


# ---------------------------------------------------------------------------
# Frozen Round 103/104 Adapter: CoreBlockProtocol -> HNetModel Main Network Slot
# ---------------------------------------------------------------------------


def _extract_core_cfg(core: Any) -> Any | None:
    """Extract underlying ``LoopedSmolConfig`` if present on ``DenseSmolCore``/``LoopedSmolCore``."""
    inner = getattr(core, "_inner", None)
    if inner is not None and hasattr(inner, "cfg"):
        return inner.cfg
    return getattr(core, "cfg", None)


class SmolCoreHNetAdapter:
    """Adapts ANY ``looped-smol.CoreBlockProtocol`` (``DenseSmolCore``, ``LoopedSmolCore``,
    ``SmolDynamicDocCore``) directly into ``hnet-repro.HNetModel``'s coarse Main Network slot.

    This adapter is the exact executable Round 104 bridge: dropping ``LoopedSmolCore(loop_depth=r)``
    into ``HNetSmolModel(cfg, core=looped_core)`` works out of the box with zero edits!
    """

    def __init__(
        self,
        core: Any,
        *,
        prefix: str = "core_",
        add_final_norm: bool = True,
        use_dynamic_doc_mask: bool | None = None,
    ) -> None:
        if not isinstance(core, CoreBlockProtocol):
            raise TypeError(
                f"SmolCoreHNetAdapter requires a frozen CoreBlockProtocol, got {type(core).__name__}"
            )
        self.core = core
        self.prefix = str(prefix)
        self.add_final_norm = bool(add_final_norm)

        sig_params = inspect.signature(core.forward_train).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        self._accepts_doc_id = has_var_kw or ("doc_id" in sig_params)
        self._accepts_dynamic_attn_fn = has_var_kw or ("dynamic_attn_fn" in sig_params)

        if use_dynamic_doc_mask is None:
            want_dyn = isinstance(core, SmolDynamicDocCore) and bool(core.use_dynamic_doc_mask)
        else:
            want_dyn = bool(use_dynamic_doc_mask)

        if isinstance(core, SmolDynamicDocCore):
            self._use_dynamic_doc_mask = bool(want_dyn and core.use_dynamic_doc_mask)
        else:
            self._use_dynamic_doc_mask = bool(want_dyn and self._accepts_doc_id)

    @property
    def spec(self) -> Any:
        return self.core.spec

    def param_specs(self, *, dtype: str = "bfloat16") -> dict[str, tuple[tuple[int, ...], str]]:
        specs = dict(self.core.param_specs(dtype=str(dtype), prefix=self.prefix))
        if self.add_final_norm:
            specs[f"{self.prefix}final_norm"] = ((int(self.core.spec.hidden_size),), str(dtype))
        return specs

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        out = dict(self.core.init_params(seed=int(seed), prefix=self.prefix))
        if self.add_final_norm:
            out[f"{self.prefix}final_norm"] = np.ones((int(self.core.spec.hidden_size),), dtype=np.float32)
        return out

    def param_wd_scales(self) -> dict[str, float]:
        scales = dict(self.core.param_wd_scales(prefix=self.prefix))
        if self.add_final_norm:
            scales[f"{self.prefix}final_norm"] = 0.0
        return scales

    def __call__(
        self,
        x: ag.Var,
        *,
        doc_id: ag.Var | None,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
    ) -> ag.Var:
        if x.ndim != 3:
            raise ValueError(f"SmolCoreHNetAdapter expects [B, M_cap, D_main], got {x.shape}")
        if self._use_dynamic_doc_mask and doc_id is not None:
            extra_kw: dict[str, Any] = {"doc_id": doc_id}
            if self._accepts_dynamic_attn_fn:
                extra_kw["dynamic_attn_fn"] = dynamic_doc_attention
            out_3d = self.core.forward_train(
                x,
                params,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                block_mask=None,
                prefix=self.prefix,
                **extra_kw,
            )
        else:
            # Strict Round 103/104 frozen CoreBlockProtocol dispatch (works identically for
            # DenseSmolCore and LoopedSmolCore straight from looped-smol/model.py!).
            out_3d = self.core.forward_train(
                x,
                params,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                block_mask=None,
                prefix=self.prefix,
            )
        if self.add_final_norm:
            b, m_cap, d = (int(v) for v in out_3d.shape)
            normed = ag.rms_norm(
                ag.reshape(out_3d, (b * m_cap, d)),
                params[f"{self.prefix}final_norm"],
                eps=float(self.core.spec.rms_norm_eps),
            )
            return ag.reshape(normed, (b, m_cap, d))
        return out_3d

    def forward_numpy(
        self,
        x: np.ndarray,
        *,
        doc_id: np.ndarray | None,
        params: dict[str, np.ndarray],
        rope_cos: np.ndarray | None = None,
        rope_sin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact ``float64`` NumPy oracle matching ``DenseSmolCore``, ``LoopedSmolCore``, and ``SmolDynamicDocCore``."""
        x64 = np.asarray(x, dtype=np.float64)
        b_dim, t_dim, d_dim = x64.shape
        m_rows = b_dim * t_dim
        sp = self.core.spec
        core_cfg = _extract_core_cfg(self.core)

        hq = int(sp.num_heads)
        hkv = int(sp.num_kv_heads)
        dh = int(sp.head_dim)
        eps = float(sp.rms_norm_eps)
        n_layers = int(sp.num_unique_layers)
        r_steps = int(sp.loop_depth)
        rope_sched = sp.rope_schedule()
        qk_norm = bool(getattr(core_cfg, "qk_norm", False))
        use_inj = bool(getattr(core_cfg, "use_input_injection", False))
        inj_a = float(getattr(core_cfg, "inject_alpha", 1.0))
        inj_b = float(getattr(core_cfg, "inject_beta", 1.0))
        use_ouro = bool(getattr(core_cfg, "use_ouro_exit_gate", False))
        use_dyn_doc = bool(self._use_dynamic_doc_mask and doc_id is not None)

        cos64 = None if rope_cos is None else np.asarray(rope_cos, dtype=np.float64)
        sin64 = None if rope_sin is None else np.asarray(rope_sin, dtype=np.float64)
        doc_eff = (
            np.asarray(doc_id, dtype=np.int32)
            if use_dyn_doc
            else np.zeros((b_dim, t_dim), dtype=np.int32)
        )

        p = self.prefix
        h_cur = x64.reshape(m_rows, d_dim)
        h_pre = h_cur.copy()
        accum_h = np.zeros_like(h_cur)
        survival = np.ones((m_rows, 1), dtype=np.float64)

        for step_idx in range(r_steps):
            if use_inj:
                step_in = _rms_norm_f64(
                    inj_a * h_cur + inj_b * h_pre,
                    np.asarray(params[f"{p}adapt_norm"], dtype=np.float64),
                    eps,
                )
            else:
                step_in = h_cur

            cur = step_in
            for li in range(n_layers):
                lp = f"{p}l{li}_"
                h = _rms_norm_f64(cur, np.asarray(params[f"{lp}norm1"], dtype=np.float64), eps)
                q = h @ np.asarray(params[f"{lp}wq"], dtype=np.float64).T
                k = h @ np.asarray(params[f"{lp}wk"], dtype=np.float64).T
                v = h @ np.asarray(params[f"{lp}wv"], dtype=np.float64).T
                if qk_norm:
                    q = _rms_norm_f64(
                        q.reshape(m_rows * hq, dh), np.asarray(params[f"{lp}q_norm"], dtype=np.float64), eps
                    ).reshape(m_rows, hq * dh)
                    k = _rms_norm_f64(
                        k.reshape(m_rows * hkv, dh), np.asarray(params[f"{lp}k_norm"], dtype=np.float64), eps
                    ).reshape(m_rows, hkv * dh)
                if rope_sched[li]:
                    assert cos64 is not None and sin64 is not None
                    q = rope_f64(q, cos64, sin64)
                    k = rope_f64(k, cos64, sin64)
                q4 = q.reshape(b_dim, t_dim, hq, dh).transpose(0, 2, 1, 3)
                k4 = k.reshape(b_dim, t_dim, hkv, dh).transpose(0, 2, 1, 3)
                v4 = v.reshape(b_dim, t_dim, hkv, dh).transpose(0, 2, 1, 3)
                attn_4d, _ = dynamic_doc_attention_f64(q4, k4, v4, doc_eff, causal=True)
                attn_2d = attn_4d.transpose(0, 2, 1, 3).reshape(m_rows, hq * dh)
                cur = cur + attn_2d @ np.asarray(params[f"{lp}wo"], dtype=np.float64).T

                h2 = _rms_norm_f64(cur, np.asarray(params[f"{lp}norm2"], dtype=np.float64), eps)
                gate = h2 @ np.asarray(params[f"{lp}wgate"], dtype=np.float64).T
                up = h2 @ np.asarray(params[f"{lp}wup"], dtype=np.float64).T
                cur = cur + (_silu_f64(gate) * up) @ np.asarray(params[f"{lp}wdown"], dtype=np.float64).T
            h_cur = cur

            if use_ouro and r_steps >= 2:
                if step_idx < r_steps - 1:
                    z_t = (
                        h_cur @ np.asarray(params[f"{p}exit_gate_w"], dtype=np.float64).T
                        + np.asarray(params[f"{p}exit_gate_b"], dtype=np.float64)
                    )
                    q_t = _sigmoid_f64(z_t)
                    p_t = survival * q_t
                    survival = survival * _sigmoid_f64(-z_t)
                    accum_h = accum_h + h_cur * p_t
                else:
                    accum_h = accum_h + h_cur * survival

        final_2d = accum_h if (use_ouro and r_steps >= 2) else h_cur
        if self.add_final_norm:
            final_2d = _rms_norm_f64(
                final_2d,
                np.asarray(params[f"{p}final_norm"], dtype=np.float64),
                eps,
            )
        return final_2d.reshape(b_dim, t_dim, d_dim)


# ---------------------------------------------------------------------------
# Unified H-Net Smol Model (Covers All 4 Controlled Variants + Round 104 Looped Hook)
# ---------------------------------------------------------------------------


class HNetSmolModel:
    """Unified zero-PyTorch builder for ``bpe_smol``, ``byte_smol``, ``hnet1_smol``, ``hnet2_smol``,
    and Round 104 ``LoopedHNetSmol`` (via pluggable ``core: CoreBlockProtocol``).
    """

    def __init__(
        self,
        cfg: HNetSmolConfig,
        *,
        core: Any | None = None,
        use_dynamic_doc_mask: bool = False,
    ) -> None:
        self.cfg = cfg
        self.use_dynamic_doc_mask = bool(use_dynamic_doc_mask)

        if core is None:
            ls_cfg = to_looped_smol_config(cfg)
            if cfg.loop_depth > 1:
                self.core: Any = LoopedSmolCore(ls_cfg)
            elif self.use_dynamic_doc_mask or cfg.checkpoint_main_layers:
                self.core = SmolDynamicDocCore(
                    ls_cfg,
                    checkpoint_layers=cfg.checkpoint_main_layers,
                    use_dynamic_doc_mask=self.use_dynamic_doc_mask,
                )
            else:
                self.core = DenseSmolCore(ls_cfg)
        else:
            if not isinstance(core, CoreBlockProtocol):
                raise TypeError(f"core must satisfy frozen CoreBlockProtocol, got {type(core).__name__}")
            if int(core.spec.hidden_size) != int(cfg.hidden_size):
                raise ValueError(
                    f"core.spec.hidden_size ({core.spec.hidden_size}) != cfg.hidden_size ({cfg.hidden_size})"
                )
            self.core = core

        if cfg.is_hierarchical:
            self.adapter: SmolCoreHNetAdapter | None = SmolCoreHNetAdapter(
                self.core,
                prefix="core_",
                add_final_norm=bool(cfg.add_main_final_norm),
                use_dynamic_doc_mask=self.use_dynamic_doc_mask,
            )
            self.hnet_cfg: Any = to_hnet_config(cfg, use_dynamic_doc_mask=self.use_dynamic_doc_mask)
            self.hnet: Any = HNetModel(self.hnet_cfg, main_core=self.adapter)
        else:
            self.adapter = None
            self.hnet_cfg = None
            self.hnet = None

    def param_specs(self, *, dtype: str | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
        dt = self.cfg.dtype if dtype is None else str(dtype)
        if self.hnet is not None:
            return dict(self.hnet.param_specs(dtype=dt))
        c = self.cfg
        d = int(c.hidden_size)
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "embed_weight": ((int(c.vocab_size), d), dt),
        }
        specs.update(self.core.param_specs(dtype=dt, prefix="core_"))
        specs["final_norm"] = ((d,), dt)
        if not c.tie_word_embeddings:
            specs["lm_head_weight"] = ((int(c.vocab_size), d), dt)
        return specs

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        if self.hnet is not None:
            return dict(self.hnet.init_params(seed=int(seed)))
        c = self.cfg
        rng = np.random.default_rng(int(seed))
        d = int(c.hidden_size)
        params: dict[str, np.ndarray] = {
            "embed_weight": _truncated_normal(rng, (int(c.vocab_size), d), c.init_std),
        }
        params.update(self.core.init_params(seed=int(seed) + 1009, prefix="core_"))
        params["final_norm"] = np.ones((d,), dtype=np.float32)
        if not c.tie_word_embeddings:
            params["lm_head_weight"] = _truncated_normal(rng, (int(c.vocab_size), d), c.init_std)
        return params

    def param_lr_scales(self) -> dict[str, float]:
        """Native Track 1 ``ag.AdamW(..., param_lr_scales=...)`` map."""
        if self.hnet is not None:
            return dict(self.hnet.param_lr_scales())
        specs = self.param_specs(dtype="float32")
        scale = float(self.cfg.main_lr_multiplier)
        return {name: scale for name in specs}

    def param_wd_scales(self) -> dict[str, float]:
        """Native Track 1 ``ag.AdamW(..., param_wd_scales=...)`` map (0 WD on embeds, norms, SSM biases)."""
        if self.hnet is not None:
            return dict(self.hnet.param_wd_scales())
        c = self.cfg
        emb_wd = 0.0 if c.no_weight_decay_on_embeddings else 1.0
        scales: dict[str, float] = {"embed_weight": emb_wd}
        scales.update(self.core.param_wd_scales(prefix="core_"))
        scales["final_norm"] = 0.0
        if not c.tie_word_embeddings:
            scales["lm_head_weight"] = emb_wd
        return scales

    def make_optimizer(
        self,
        params: dict[str, Any],
        *,
        lr: float | None = None,
        weight_decay: float | None = None,
        max_grad_norm: float | None = None,
        master_weights: bool | None = None,
        stochastic_rounding: bool | None = None,
        seed: int = 0,
    ) -> ag.AdamW:
        """Construct native Track 1 ``ag.AdamW`` with exact H-Net stage LR & Playbook WD scales."""
        c = self.cfg
        eff_lr = float(c.peak_lr if lr is None else lr)
        eff_wd = float(c.weight_decay if weight_decay is None else weight_decay)
        eff_clip = c.max_grad_norm if max_grad_norm is None else max_grad_norm
        use_sr = (c.optimizer_mode == "adamw_sr") if stochastic_rounding is None else bool(stochastic_rounding)
        use_mw = (not use_sr) if master_weights is None else bool(master_weights)
        return ag.AdamW(
            params,
            lr=eff_lr,
            betas=(float(c.adam_beta1), float(c.adam_beta2)),
            eps=float(c.adam_eps),
            weight_decay=eff_wd,
            param_lr_scales=self.param_lr_scales(),
            param_wd_scales=self.param_wd_scales(),
            max_grad_norm=eff_clip,
            master_weights=use_mw,
            stochastic_rounding=use_sr,
            seed=int(seed),
        )

    def batch_specs(
        self,
        *,
        batch_size: int,
        use_embedding_segments: bool = False,
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        if self.hnet is not None:
            return dict(self.hnet.batch_specs(batch_size=batch_size, use_embedding_segments=use_embedding_segments))
        b = int(batch_size)
        s = int(self.cfg.seq_len)
        m = b * s
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "input_ids": ((m,), "int32"),
            "target_ids": ((m,), "int32"),
            "rope_cos": ((s, int(self.cfg.head_dim) // 2), "float32"),
            "rope_sin": ((s, int(self.cfg.head_dim) // 2), "float32"),
        }
        if self.use_dynamic_doc_mask:
            specs["doc_id"] = ((b, s), "int32")
        if use_embedding_segments:
            specs["embed_offsets"] = ((int(self.cfg.vocab_size) + 1,), "int32")
            specs["embed_pos"] = ((m,), "int32")
        return specs

    def prepare_batch_numpy(
        self,
        seqs: np.ndarray,
        *,
        doc_id: np.ndarray | None = None,
        use_embedding_segments: bool = False,
    ) -> dict[str, np.ndarray]:
        """Pack ``int[B, seq_len + 1]`` token or UTF-8 byte windows into a model-ready batch dict."""
        arr = np.asarray(seqs, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        b, l_plus_1 = arr.shape
        l_dim = int(self.cfg.seq_len)
        if l_plus_1 != l_dim + 1:
            raise ValueError(f"seqs must have length seq_len + 1 = {l_dim + 1}, got {l_plus_1}")
        inp = np.ascontiguousarray(arr[:, :-1].reshape(b * l_dim), dtype=np.int32)
        tgt = np.ascontiguousarray(arr[:, 1:].reshape(b * l_dim), dtype=np.int32)
        cos, sin = ag.rope_cos_sin(
            int(self.cfg.main_seq_len),
            int(self.cfg.head_dim),
            theta=float(self.cfg.rope_theta),
        )
        batch: dict[str, np.ndarray] = {
            "input_ids": inp,
            "target_ids": tgt,
            "rope_cos": cos,
            "rope_sin": sin,
        }
        if self.hnet is not None or self.use_dynamic_doc_mask:
            batch["doc_id"] = (
                np.zeros((b, l_dim), dtype=np.int32)
                if doc_id is None
                else np.ascontiguousarray(doc_id, dtype=np.int32).reshape(b, l_dim)
            )
        if use_embedding_segments:
            off, pos = ag.prepare_embedding_segments(inp, int(self.cfg.vocab_size))
            batch["embed_offsets"] = off
            batch["embed_pos"] = pos
        return batch

    def make_loss_fn(
        self,
        *,
        batch_size: int,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
    ) -> Callable[..., ag.Var]:
        if self.hnet is not None:
            return self.hnet.make_loss_fn(
                batch_size=batch_size,
                ignore_index=ignore_index,
                use_embedding_segments=use_embedding_segments,
            )
        c = self.cfg
        b = int(batch_size)
        s = int(c.seq_len)
        d = int(c.hidden_size)
        param_keys = tuple(self.param_specs().keys())
        ign = int(ignore_index)
        core_adapter = SmolCoreHNetAdapter(
            self.core,
            prefix="core_",
            add_final_norm=False,
            use_dynamic_doc_mask=self.use_dynamic_doc_mask,
        )

        def smol_loss_fn(**kwargs: ag.Var) -> ag.Var:
            params = {k: kwargs[k] for k in param_keys}
            emb = ag.embedding(
                params["embed_weight"],
                kwargs["input_ids"],
                offsets=kwargs["embed_offsets"] if use_embedding_segments else None,
                pos=kwargs["embed_pos"] if use_embedding_segments else None,
            )
            h_3d = ag.reshape(emb, (b, s, d))
            h_3d = core_adapter(
                h_3d,
                doc_id=kwargs.get("doc_id"),
                params=params,
                rope_cos=kwargs["rope_cos"],
                rope_sin=kwargs["rope_sin"],
            )
            h_final = ag.rms_norm(ag.reshape(h_3d, (b * s, d)), params["final_norm"], eps=c.rms_norm_eps)
            lm_w = params["embed_weight"] if c.tie_word_embeddings else params["lm_head_weight"]
            return ag.linear_cross_entropy(
                h_final,
                lm_w,
                kwargs["target_ids"],
                ignore_index=ign,
                z_loss=float(c.z_loss_coeff),
            )

        return smol_loss_fn

    def build_step(
        self,
        *,
        batch_size: int = 1,
        dtype: str | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
        optimize: bool = True,
    ) -> ag.AutogradStep:
        """Trace and pack a static ``ag.AutogradStep`` (``StepGraph`` + ``SlabPlan``)."""
        if self.hnet is not None:
            return self.hnet.build_step(
                batch_size=batch_size,
                dtype=dtype,
                ignore_index=ignore_index,
                use_embedding_segments=use_embedding_segments,
                optimize=optimize,
            )
        p_specs = self.param_specs(dtype=dtype)
        b_specs = self.batch_specs(batch_size=batch_size, use_embedding_segments=use_embedding_segments)
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())
        p_set = set(p_specs.keys())
        argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
        loss_fn = self.make_loss_fn(
            batch_size=batch_size,
            ignore_index=ignore_index,
            use_embedding_segments=use_embedding_segments,
        )

        def _positional_loss(*args: ag.Var) -> ag.Var:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        return ag.value_and_grad(
            _positional_loss,
            specs=all_specs,
            argnums=argnums,
            name=f"hnet_smol_{self.cfg.name}",
            optimize=optimize,
        )

    def plan_vram(
        self,
        *,
        batch_size: int = 1,
        device: str = "b200",
        dtype: str | None = None,
        optimizer: str = "adamw",
        master_weights: bool | None = None,
        stochastic_rounding: bool | None = None,
        max_grad_norm: float | None = 1.0,
        micro_steps: int = 1,
        world_size: int = 1,
    ) -> dict[str, Any]:
        """Run ``$0.00`` CPU static-slab VRAM planning via ``ag.Trainer.plan_memory``."""
        eff_dt = self.cfg.dtype if dtype is None else str(dtype)
        use_sr = (optimizer == "adamw_sr") if stochastic_rounding is None else bool(stochastic_rounding)
        use_mw = (not use_sr) if master_weights is None else bool(master_weights)
        p_specs = self.param_specs(dtype=eff_dt)
        b_specs = self.batch_specs(batch_size=batch_size, use_embedding_segments=True)
        loss_fn = self.make_loss_fn(batch_size=batch_size, use_embedding_segments=True)
        return ag.Trainer.plan_memory(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            device=device,
            optimizer=optimizer,
            master_weights=use_mw,
            stochastic_rounding=use_sr,
            param_lr_scales=self.param_lr_scales(),
            param_wd_scales=self.param_wd_scales(),
            max_grad_norm=max_grad_norm,
            micro_steps=micro_steps,
            world_size=world_size,
            name=f"plan_{self.cfg.name}_{optimizer}",
        )

    def forward_ref_f64(
        self,
        params: dict[str, np.ndarray],
        input_ids: np.ndarray,
        *,
        doc_id: np.ndarray | None = None,
        rope_cos: np.ndarray | None = None,
        rope_sin: np.ndarray | None = None,
        target_ids: np.ndarray | None = None,
        ignore_index: int = -100,
    ) -> dict[str, Any]:
        """Independent pure-NumPy ``float64`` forward oracle for all 4 variants + Looped cores."""
        inp = np.asarray(input_ids, dtype=np.int64)
        l_dim = int(self.cfg.seq_len)
        if inp.ndim == 1:
            b = inp.size // l_dim
            inp_2d = inp.reshape(b, l_dim)
        else:
            b, l_dim = inp.shape
            inp_2d = inp
        doc = (
            np.zeros((b, l_dim), dtype=np.int32)
            if doc_id is None
            else np.asarray(doc_id, dtype=np.int32).reshape(b, l_dim)
        )
        if rope_cos is None or rope_sin is None:
            rope_cos, rope_sin = ag.rope_cos_sin(
                int(self.cfg.main_seq_len),
                int(self.cfg.head_dim),
                theta=float(self.cfg.rope_theta),
            )
        if self.hnet is not None:
            return dict(
                self.hnet.forward_ref_f64(
                    params,
                    inp_2d.reshape(b * l_dim),
                    doc,
                    rope_cos,
                    rope_sin,
                    target_ids=target_ids,
                    ignore_index=ignore_index,
                )
            )

        # Isotropic bpe_smol / byte_smol float64 oracle delegating core math through SmolCoreHNetAdapter
        d = int(self.cfg.hidden_size)
        emb_w = np.asarray(params["embed_weight"], dtype=np.float64)
        x0 = emb_w[inp_2d.reshape(b * l_dim)].reshape(b, l_dim, d)
        core_adapter = SmolCoreHNetAdapter(
            self.core,
            prefix="core_",
            add_final_norm=False,
            use_dynamic_doc_mask=self.use_dynamic_doc_mask,
        )
        h_core = core_adapter.forward_numpy(
            x0,
            doc_id=(doc if self.use_dynamic_doc_mask else None),
            params=params,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        h_final = _rms_norm_f64(
            h_core.reshape(b * l_dim, d),
            np.asarray(params["final_norm"], dtype=np.float64),
            float(self.cfg.rms_norm_eps),
        )
        lm_w = emb_w if self.cfg.tie_word_embeddings else np.asarray(params["lm_head_weight"], dtype=np.float64)
        logits_2d = h_final @ lm_w.T
        logits = logits_2d.reshape(b, l_dim, int(self.cfg.vocab_size))
        result: dict[str, Any] = {
            "logits": logits,
            "hidden": h_final.reshape(b, l_dim, d),
            "stages": [],
            "ratio_loss_total": 0.0,
        }
        if target_ids is not None:
            tgt = np.asarray(target_ids, dtype=np.int64).reshape(b * l_dim)
            valid = tgt != int(ignore_index)
            if np.any(valid):
                lg_v = logits_2d[valid]
                tg_v = tgt[valid]
                mx = np.max(lg_v, axis=-1, keepdims=True)
                lse = mx[:, 0] + np.log(np.sum(np.exp(lg_v - mx), axis=-1))
                ce = float(np.mean(lse - lg_v[np.arange(tg_v.size), tg_v]))
                z_loss = float(self.cfg.z_loss_coeff) * float(np.mean(lse * lse))
            else:
                ce = 0.0
                z_loss = 0.0
            result["ce_loss"] = ce
            result["z_loss"] = z_loss
            result["loss"] = ce + z_loss
            if self.cfg.is_byte_level:
                result["bpb"] = ce / math.log(2.0)
        return result


# ---------------------------------------------------------------------------
# $0.00 CPU Static-Slab VRAM & Embedding-Reallocation Matrix (135M / 360M / 3B)
# ---------------------------------------------------------------------------


def plan_vram_matrix(
    *,
    scales: Sequence[str] = ("proxy_135m", "proxy_360m", "smollm3_3b"),
    variants: Sequence[str] = VARIANTS,
    optimizers: Sequence[str] = ("adamw", "adamw_sr"),
    device: str = "b200",
    batch_size: int = 1,
    checkpoint_isotropic: bool = True,
    include_span_matched_3b: bool = True,
) -> list[dict[str, Any]]:
    """Run ``$0.00`` CPU ``ag.Trainer.plan_memory(...)`` across all 4 variants & scales.

    Quantifies:
      - Exact BPE embedding parameter savings (e.g. ``262.7M`` at ``SmolLM3-3B``) reallocated
        into Mamba-2 byte encoder/decoder stages.
      - Static-slab peak activation VRAM & savings percentage.
      - ``adamw`` vs ``adamw_sr`` optimizer state savings on Blackwell B200 / B300.
      - Optional span-matched 3B comparison (``bpe_smol_3b`` at 4,096 tokens vs raw byte
        models at 16,384 bytes ~= 4,096 BPE tokens!).
    """
    rows: list[dict[str, Any]] = []
    for scale in scales:
        bpe_base = get_preset("bpe_smol", scale)
        for variant in variants:
            cfg = get_preset(variant, scale)
            if not cfg.is_hierarchical and checkpoint_isotropic:
                cfg = cfg.with_overrides(checkpoint_main_layers=True)
            model = HNetSmolModel(cfg, use_dynamic_doc_mask=cfg.is_hierarchical)
            realloc = cfg.embedding_reallocation_report(bpe_base)
            for opt in optimizers:
                plan = model.plan_vram(
                    batch_size=batch_size,
                    device=device,
                    dtype="bfloat16",
                    optimizer=opt,
                )
                rows.append(
                    {
                        "label": f"{cfg.name}_{opt}",
                        "scale": scale,
                        "variant": variant,
                        "optimizer": opt,
                        "device": device,
                        "seq_len": int(cfg.seq_len),
                        "main_seq_len": int(cfg.main_seq_len),
                        "checkpoint_main": bool(cfg.checkpoint_main_layers),
                        "arch_layout": cfg.arch_layout,
                        "total_params": cfg.parameter_count(),
                        "embedding_params": cfg.embedding_parameter_count(),
                        "freed_embedding_params": realloc["freed_embedding_params"],
                        "stage_params": cfg.stages_parameter_count(),
                        "main_params": cfg.main_network_parameter_count(),
                        "net_param_delta_vs_bpe": realloc["net_param_delta_vs_bpe"],
                        "params_gb": round(int(plan["params_bytes"]) / 1e9, 3),
                        "grads_gb": round(int(plan["grads_bytes"]) / 1e9, 3),
                        "optimizer_gb": round(int(plan["optimizer_state_bytes"]) / 1e9, 3),
                        "slab_peak_gb": round(int(plan["slab_peak_bytes"]) / 1e9, 3),
                        "slab_naive_gb": round(int(plan["slab_naive_bytes"]) / 1e9, 3),
                        "slab_savings_pct": round(float(plan["slab_savings_pct"]), 2),
                        "total_vram_gb": round(int(plan["total_accounted_bytes"]) / 1e9, 3),
                        "fits": bool(plan.get("fits", True)),
                        "span_matched_16k_bytes": False,
                    }
                )

    if include_span_matched_3b and "smollm3_3b" in scales:
        bpe_3b = get_preset("bpe_smol", "smollm3_3b")
        span_cfgs = [
            _cfg_mod.byte_smol_3b(seq_len=16384, checkpoint_main_layers=checkpoint_isotropic),
            _cfg_mod.hnet1_smol_3b(seq_len=16384, max_chunks=3072, checkpoint_main_layers=True),
            _cfg_mod.hnet2_smol_3b(
                seq_len=16384,
                max_chunks_0=6144,
                max_chunks_1=2048,
                checkpoint_main_layers=True,
            ),
        ]
        for cfg in span_cfgs:
            if cfg.variant not in variants:
                continue
            model = HNetSmolModel(cfg, use_dynamic_doc_mask=cfg.is_hierarchical)
            realloc = cfg.embedding_reallocation_report(bpe_3b)
            for opt in optimizers:
                plan = model.plan_vram(
                    batch_size=batch_size,
                    device=device,
                    dtype="bfloat16",
                    optimizer=opt,
                )
                rows.append(
                    {
                        "label": f"{cfg.name}_16kB_{opt}",
                        "scale": "smollm3_3b_16kB",
                        "variant": cfg.variant,
                        "optimizer": opt,
                        "device": device,
                        "seq_len": int(cfg.seq_len),
                        "main_seq_len": int(cfg.main_seq_len),
                        "checkpoint_main": bool(cfg.checkpoint_main_layers),
                        "arch_layout": cfg.arch_layout,
                        "total_params": cfg.parameter_count(),
                        "embedding_params": cfg.embedding_parameter_count(),
                        "freed_embedding_params": realloc["freed_embedding_params"],
                        "stage_params": cfg.stages_parameter_count(),
                        "main_params": cfg.main_network_parameter_count(),
                        "net_param_delta_vs_bpe": realloc["net_param_delta_vs_bpe"],
                        "params_gb": round(int(plan["params_bytes"]) / 1e9, 3),
                        "grads_gb": round(int(plan["grads_bytes"]) / 1e9, 3),
                        "optimizer_gb": round(int(plan["optimizer_state_bytes"]) / 1e9, 3),
                        "slab_peak_gb": round(int(plan["slab_peak_bytes"]) / 1e9, 3),
                        "slab_naive_gb": round(int(plan["slab_naive_bytes"]) / 1e9, 3),
                        "slab_savings_pct": round(float(plan["slab_savings_pct"]), 2),
                        "total_vram_gb": round(int(plan["total_accounted_bytes"]) / 1e9, 3),
                        "fits": bool(plan.get("fits", True)),
                        "span_matched_16k_bytes": True,
                    }
                )
    return rows
