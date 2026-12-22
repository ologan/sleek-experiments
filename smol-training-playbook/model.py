# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch SmolLM3 Model on ``sleek.autograd`` + Exact ``float64`` NumPy Oracle.

Implements the exact SmolLM3 architecture from HuggingFaceTB's *Smol Training Playbook* using
strictly public ``sleek.*`` and ``sleek.autograd.*`` APIs (zero PyTorch, zero ``sleek._*``):

  - **GQA (Grouped-Query Attention)** (SmolLM3-3B uses 4:1 ratio: 16 Q / 4 KV heads, ``head_dim=128``)
  - **Hybrid 3:1 RoPE:NoPE** (``no_rope_layer_interval=4``: layers 0,1,2 apply RoPE; layer 3 omits RoPE)
  - **Intra-Document Causal Masking** via ``sleek.create_block_mask(..., doc_id=doc_ids)`` + per-doc
    RoPE position resets
  - **Pre-norm RMSNorm + SwiGLU FFN** (automatically fused into ``add_rms_norm`` / ``swiglu`` by
    Sleek's proof-carrying e-graph optimizer)
  - **Tied or Untied Embeddings** + fused chunked ``ag.linear_cross_entropy(..., z_loss=...)``
  - **Optional Stability Ablations**: QK-Norm, PaLM Z-loss (both fused in ``linear_cross_entropy``
    and standalone pure-PTX ``custom_vjp``), and No-Weight-Decay-on-Embeddings (``PlaybookAdamW``)
  - **Looped SmolLM3 Hook**: ``loop_depth >= 2`` weight-tied recurrent core execution over the
    4-layer ``3:1 RoPE:NoPE`` macro-block with optional truncated BPTT via ``ag.stop_gradient``!
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import sleek.autograd as ag
from config import SmolPlaybookConfig
from ptx_helpers import (
    z_loss_bwd_logits_gpu,
    z_loss_bwd_ref_f64,
    z_loss_fwd_ref_f64,
    z_loss_logit_monitor_gpu,
)

__all__ = [
    "PlaybookAdamW",
    "build_smol_step",
    "init_smol_params",
    "make_smol_loss_fn",
    "params_to_cuda",
    "plan_smol_vram",
    "smol_batch_specs",
    "smol_forward_hidden_var",
    "smol_forward_ref_f64",
    "smol_param_specs",
    "z_loss_from_logits",
]


# ---------------------------------------------------------------------------
# Parameter Specs & Deterministic Playbook Initialization
# ---------------------------------------------------------------------------


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    """Truncated normal init ``N(0, std^2)`` clipped to ``[-2*std, 2*std]`` (Playbook Table 1)."""
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def smol_param_specs(
    cfg: SmolPlaybookConfig,
    *,
    dtype: str | None = None,
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Symbolic ``{param_name: (shape, dtype)}`` specs (allocates 0 bytes; for ``plan_memory``)."""
    dt = cfg.dtype if dtype is None else str(dtype)
    d = cfg.hidden_size
    hq_d = cfg.num_attention_heads * cfg.head_dim
    hkv_d = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size

    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "embed_weight": ((cfg.vocab_size, d), dt),
    }
    for i in range(cfg.num_hidden_layers):
        specs[f"l{i}_norm1"] = ((d,), dt)
        specs[f"l{i}_wq"] = ((hq_d, d), dt)
        specs[f"l{i}_wk"] = ((hkv_d, d), dt)
        specs[f"l{i}_wv"] = ((hkv_d, d), dt)
        specs[f"l{i}_wo"] = ((d, hq_d), dt)
        if cfg.qk_norm:
            specs[f"l{i}_q_norm"] = ((cfg.head_dim,), dt)
            specs[f"l{i}_k_norm"] = ((cfg.head_dim,), dt)
        specs[f"l{i}_norm2"] = ((d,), dt)
        specs[f"l{i}_wgate"] = ((inter, d), dt)
        specs[f"l{i}_wup"] = ((inter, d), dt)
        specs[f"l{i}_wdown"] = ((d, inter), dt)
    specs["final_norm"] = ((d,), dt)
    if not cfg.tie_word_embeddings:
        specs["lm_head_weight"] = ((cfg.vocab_size, d), dt)
    return specs


def init_smol_params(
    cfg: SmolPlaybookConfig,
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Deterministically initialize SmolLM3 NumPy FP32 parameters matching ``cfg.parameter_count()``."""
    rng = np.random.default_rng(int(seed))
    std = float(cfg.init_std)
    specs = smol_param_specs(cfg, dtype="float32")
    params: dict[str, np.ndarray] = {}
    for name, (shape, _dt) in specs.items():
        if "norm" in name:
            params[name] = np.ones(shape, dtype=np.float32)
        else:
            params[name] = _truncated_normal(rng, shape, std)
    return params


def params_to_cuda(params: dict[str, np.ndarray], *, dtype: str = "bfloat16") -> dict[str, Any]:
    """Upload CPU FP32 NumPy parameter dict to CUDA ``sleek.Tensor`` (``bfloat16`` or ``float32``)."""
    import sleek
    from sleek.quant import f32_to_bf16_u16

    out: dict[str, Any] = {}
    for name, arr in params.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "bfloat16":
            u16 = f32_to_bf16_u16(arr_f32)
            out[name] = sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(arr_f32.shape)
        elif dtype == "float32":
            out[name] = sleek.from_numpy(arr_f32).to("cuda")
        else:
            raise ValueError(f"unsupported CUDA parameter dtype: {dtype!r}")
    return out


def smol_batch_specs(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    use_embedding_segments: bool = False,
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Build batch tensor specs for ``ag.Trainer`` / ``ag.value_and_grad``."""
    m = int(batch_size) * int(cfg.seq_len)
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "input_ids": ((m,), "int32"),
        "target_ids": ((m,), "int32"),
    }
    if any(cfg.rope_schedule()):
        specs["rope_cos"] = ((m, cfg.head_dim // 2), "float32")
        specs["rope_sin"] = ((m, cfg.head_dim // 2), "float32")
    if use_embedding_segments:
        specs["embed_offsets"] = ((cfg.vocab_size + 1,), "int32")
        specs["embed_pos"] = ((m,), "int32")
    return specs


# ---------------------------------------------------------------------------
# Differentiable Z-Loss Custom VJP (CPU float64 Oracle + GPU Pure-PTX 8.8)
# ---------------------------------------------------------------------------


def z_loss_from_logits(
    logits: ag.Var,
    targets: ag.Var,
    *,
    z_loss_coeff: float,
    ignore_index: int = -100,
) -> ag.Var:
    """Differentiable PaLM Z-loss ``mean_{valid}(z_loss_coeff * logsumexp(logits)^2)``.

    Backed by exact ``float64`` NumPy reference on CPU and our pure-PTX 8.8 ``0 B``-spill
    ``smol_z_loss_logit_monitor`` / ``smol_z_loss_bwd_logits`` kernels on GPU!
    """
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"z_loss_from_logits expects logits:[M, V] and targets:[M], got {logits.shape} and {targets.shape}"
        )
    ln, tn = logits.name, targets.name
    zl = float(z_loss_coeff)
    ign = int(ignore_index)

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        res = z_loss_fwd_ref_f64(ctx[ln], ctx[tn], z_loss_coeff=zl, ignore_index=ign)
        ctx[outs[0]][0] = res["mean_z_loss"]

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            g = float(ctx[douts[0]].reshape(-1)[0])
            dz = z_loss_bwd_ref_f64(ctx[ln], ctx[tn], g, z_loss_coeff=zl, ignore_index=ign)
            ctx[dins[0]][...] = dz.astype(ctx[dins[0]].dtype)

    def _fwd_gpu(bufs: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        import sleek

        _lse, _mx, z_per_tok = z_loss_logit_monitor_gpu(
            bufs[ins[0]], bufs[ins[1]], z_loss_coeff=zl, ignore_index=ign
        )
        tgt_host = bufs[ins[1]].cpu().numpy()
        valid = int(np.sum(tgt_host != ign))
        z_host = z_per_tok.cpu().numpy().astype(np.float64)
        mean_val = float(np.sum(z_host) / max(1, valid))
        bufs[outs[0]].copy_(sleek.from_numpy(np.array([mean_val], dtype=np.float32)))

    def _bwd_gpu(
        bufs: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        lse, _mx, _zp = z_loss_logit_monitor_gpu(
            bufs[ins[0]], bufs[ins[1]], z_loss_coeff=zl, ignore_index=ign
        )
        tgt_host = bufs[ins[1]].cpu().numpy()
        valid = max(1, int(np.sum(tgt_host != ign)))
        g = float(bufs[douts[0]].cpu().numpy().reshape(-1)[0])
        z_loss_bwd_logits_gpu(
            bufs[ins[0]],
            lse,
            bufs[ins[1]],
            two_lambda_scale=(2.0 * zl * g) / float(valid),
            ignore_index=ign,
            d_logits_out=bufs[dins[0]],
        )

    (out,) = ag.custom_vjp(
        "smol_z_loss",
        inputs=(logits, targets),
        out_specs=(("zloss", (1,), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
    )
    return out


# ---------------------------------------------------------------------------
# Traced SmolLM3 Transformer Block & Full Model (sleek.autograd)
# ---------------------------------------------------------------------------


def _smol_layer_var(
    x: ag.Var,
    *,
    layer_idx: int,
    cfg: SmolPlaybookConfig,
    batch_size: int,
    params: dict[str, ag.Var],
    rope_cos: ag.Var | None,
    rope_sin: ag.Var | None,
    block_mask: Any | None,
) -> ag.Var:
    """Single SmolLM3 decoder block: Pre-RMSNorm -> GQA (RoPE or NoPE) -> Pre-RMSNorm -> SwiGLU."""
    b = int(batch_size)
    t = int(cfg.seq_len)
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    dh = int(cfg.head_dim)
    m = b * t

    h = ag.rms_norm(x, params[f"l{layer_idx}_norm1"], eps=cfg.rms_norm_eps)
    q = ag.linear(h, params[f"l{layer_idx}_wq"])
    k = ag.linear(h, params[f"l{layer_idx}_wk"])
    v = ag.linear(h, params[f"l{layer_idx}_wv"])

    if cfg.qk_norm:
        q = ag.reshape(
            ag.rms_norm(ag.reshape(q, (m * hq, dh)), params[f"l{layer_idx}_q_norm"], eps=cfg.rms_norm_eps),
            (m, hq * dh),
        )
        k = ag.reshape(
            ag.rms_norm(ag.reshape(k, (m * hkv, dh)), params[f"l{layer_idx}_k_norm"], eps=cfg.rms_norm_eps),
            (m, hkv * dh),
        )

    # Hybrid 3:1 RoPE:NoPE (Playbook §"Hybrid Positional Encoding Approaches")
    if cfg.layer_uses_rope(layer_idx):
        if rope_cos is None or rope_sin is None:
            raise ValueError(f"layer {layer_idx} requires RoPE but rope_cos/rope_sin were None")
        q = ag.rope(q, rope_cos, rope_sin)
        k = ag.rope(k, rope_cos, rope_sin)

    q4 = ag.transpose(ag.reshape(q, (b, t, hq, dh)), 1, 2)
    k4 = ag.transpose(ag.reshape(k, (b, t, hkv, dh)), 1, 2)
    v4 = ag.transpose(ag.reshape(v, (b, t, hkv, dh)), 1, 2)

    if block_mask is not None:
        attn_4d = ag.attention(q4, k4, v4, block_mask=block_mask)
    else:
        attn_4d = ag.attention(q4, k4, v4, causal=True)

    attn_2d = ag.reshape(ag.transpose(attn_4d, 1, 2), (m, hq * dh))
    attn_out = ag.linear(attn_2d, params[f"l{layer_idx}_wo"])
    x = ag.add(x, attn_out)

    h2 = ag.rms_norm(x, params[f"l{layer_idx}_norm2"], eps=cfg.rms_norm_eps)
    gate = ag.linear(h2, params[f"l{layer_idx}_wgate"])
    up = ag.linear(h2, params[f"l{layer_idx}_wup"])
    mlp_out = ag.linear(ag.swiglu(gate, up), params[f"l{layer_idx}_wdown"])
    return ag.add(x, mlp_out)


def smol_forward_hidden_var(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    input_ids: ag.Var,
    params: dict[str, ag.Var],
    rope_cos: ag.Var | None = None,
    rope_sin: ag.Var | None = None,
    embed_offsets: ag.Var | None = None,
    embed_pos: ag.Var | None = None,
    block_mask: Any | None = None,
) -> ag.Var:
    """Trace full SmolLM3 (or Looped SmolLM3 when ``cfg.loop_depth > 1``) final hidden state ``[B*T, D]``."""
    x = ag.embedding(params["embed_weight"], input_ids, offsets=embed_offsets, pos=embed_pos)

    def _run_block(h_in: ag.Var, layer_idx: int, tag: str) -> ag.Var:
        if cfg.checkpoint_layers:
            with ag.region(tag, recompute=True):
                return _smol_layer_var(
                    h_in,
                    layer_idx=layer_idx,
                    cfg=cfg,
                    batch_size=batch_size,
                    params=params,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    block_mask=block_mask,
                )
        return _smol_layer_var(
            h_in,
            layer_idx=layer_idx,
            cfg=cfg,
            batch_size=batch_size,
            params=params,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            block_mask=block_mask,
        )

    if cfg.loop_depth == 1:
        for i in range(cfg.num_hidden_layers):
            x = _run_block(x, i, f"layer_{i}")
    else:
        n_pre = cfg.num_prelude_layers
        core_start = n_pre
        core_end = n_pre + cfg.loop_core_layers
        bptt_k = cfg.loop_depth if cfg.loop_bptt_steps is None else int(cfg.loop_bptt_steps)
        detach_after = cfg.loop_depth - bptt_k  # detach after this many recurrent loops

        for i in range(0, core_start):
            x = _run_block(x, i, f"prelude_{i}")

        for step_idx in range(cfg.loop_depth):
            for i in range(core_start, core_end):
                x = _run_block(x, i, f"loop{step_idx}_core{i}")
            if detach_after > 0 and (step_idx + 1) == detach_after:
                x = ag.stop_gradient(x)

        for i in range(core_end, cfg.num_hidden_layers):
            x = _run_block(x, i, f"coda_{i}")

    return ag.rms_norm(x, params["final_norm"], eps=cfg.rms_norm_eps)


def make_smol_loss_fn(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    block_mask: Any | None = None,
    ignore_index: int = -100,
    use_embedding_segments: bool = False,
) -> Callable[..., ag.Var]:
    """Create a ``sleek.autograd.Trainer`` / ``ag.value_and_grad`` compatible loss function."""
    param_keys = tuple(smol_param_specs(cfg).keys())
    has_rope = any(cfg.rope_schedule())

    def smol_loss_fn(**kwargs: ag.Var) -> ag.Var:
        params = {k: kwargs[k] for k in param_keys}
        h_final = smol_forward_hidden_var(
            cfg,
            batch_size=batch_size,
            input_ids=kwargs["input_ids"],
            params=params,
            rope_cos=kwargs["rope_cos"] if has_rope else None,
            rope_sin=kwargs["rope_sin"] if has_rope else None,
            embed_offsets=kwargs["embed_offsets"] if use_embedding_segments else None,
            embed_pos=kwargs["embed_pos"] if use_embedding_segments else None,
            block_mask=block_mask,
        )
        lm_w = params["embed_weight"] if cfg.tie_word_embeddings else params["lm_head_weight"]
        return ag.linear_cross_entropy(
            h_final,
            lm_w,
            kwargs["target_ids"],
            ignore_index=int(ignore_index),
            z_loss=float(cfg.z_loss_coeff),
        )

    return smol_loss_fn


def build_smol_step(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    block_mask: Any | None = None,
    dtype: str | None = None,
    ignore_index: int = -100,
    use_embedding_segments: bool = False,
    optimize: bool = True,
) -> ag.AutogradStep:
    """Trace & pack a static ``ag.AutogradStep`` (``StepGraph`` + ``SlabPlan``) for SmolLM3."""
    p_specs = smol_param_specs(cfg, dtype=dtype)
    b_specs = smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=use_embedding_segments)
    all_specs = {**b_specs, **p_specs}
    arg_names = list(all_specs.keys())
    p_set = set(p_specs.keys())
    argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
    loss_fn = make_smol_loss_fn(
        cfg,
        batch_size=batch_size,
        block_mask=block_mask,
        ignore_index=ignore_index,
        use_embedding_segments=use_embedding_segments,
    )

    def _positional_loss(*args: ag.Var) -> ag.Var:
        return loss_fn(**dict(zip(arg_names, args, strict=True)))

    return ag.value_and_grad(
        _positional_loss,
        specs=all_specs,
        argnums=argnums,
        name=f"smol_{cfg.name}_L{cfg.effective_depth}",
        optimize=optimize,
    )


def plan_smol_vram(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    device: str = "b200",
    dtype: str = "bfloat16",
    optimizer_mode: str | None = None,
    micro_steps: int = 1,
    world_size: int = 1,
) -> dict[str, Any]:
    """Run ``$0.00`` CPU static-slab VRAM planning via ``ag.Trainer.plan_memory``."""
    opt_mode = cfg.optimizer_mode if optimizer_mode is None else str(optimizer_mode)
    p_specs = smol_param_specs(cfg, dtype=dtype)
    b_specs = smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=True)
    loss_fn = make_smol_loss_fn(cfg, batch_size=batch_size, block_mask=None, use_embedding_segments=True)
    return ag.Trainer.plan_memory(
        loss_fn,
        param_specs=p_specs,
        batch_specs=b_specs,
        device=device,
        optimizer=opt_mode,
        master_weights=(opt_mode != "adamw_sr"),
        stochastic_rounding=(opt_mode == "adamw_sr"),
        max_grad_norm=cfg.max_grad_norm,
        micro_steps=micro_steps,
        world_size=world_size,
        name=f"plan_{cfg.name}_{opt_mode}",
    )


# ---------------------------------------------------------------------------
# Playbook AdamW Wrapper (Excludes Embeddings & RMSNorm from Weight Decay)
# ---------------------------------------------------------------------------


class PlaybookAdamW:
    """Two-group AdamW honoring Playbook §'Removing Weight Decay from Embeddings'.

    Wraps public ``sleek.autograd.AdamW`` with:
      - Group 1 (``wd = cfg.weight_decay``): 2-D transformer projection weights (Q/K/V/O, SwiGLU)
      - Group 2 (``wd = 0.0``): ``embed_weight``, ``lm_head_weight`` (if untied), and 1-D RMSNorms
    Works on CPU NumPy params inside ``ag.Trainer(..., optimizer=...)`` (for GPU single-CUDAGraph
    capture, pass ``optimizer='adamw'`` or ``'adamw_sr'`` directly to ``ag.Trainer``).
    """

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        max_grad_norm: float | None = 1.0,
        no_wd_embeddings: bool = True,
        stochastic_rounding: bool = False,
        master_weights: bool = True,
    ) -> None:
        self._decay_keys: set[str] = set()
        self._no_decay_keys: set[str] = set()
        for k, v in params.items():
            is_embed_or_norm = (
                "embed" in k or "lm_head" in k or "norm" in k or len(v.shape) < 2
            )
            if no_wd_embeddings and is_embed_or_norm:
                self._no_decay_keys.add(k)
            else:
                self._decay_keys.add(k)

        decay_params = {k: params[k] for k in sorted(self._decay_keys)}
        no_decay_params = {k: params[k] for k in sorted(self._no_decay_keys)}
        self._max_grad_norm = max_grad_norm
        self._decay_opt = (
            ag.AdamW(
                decay_params,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                max_grad_norm=None,
                master_weights=master_weights,
                stochastic_rounding=stochastic_rounding,
            )
            if decay_params
            else None
        )
        self._no_decay_opt = (
            ag.AdamW(
                no_decay_params,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=0.0,
                max_grad_norm=None,
                master_weights=master_weights,
                stochastic_rounding=stochastic_rounding,
            )
            if no_decay_params
            else None
        )
        self.lr = float(lr)
        self.step_count = 0
        self.last_grad_norm = 0.0

    @property
    def decay_param_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._decay_keys))

    @property
    def no_decay_param_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._no_decay_keys))

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        if self._decay_opt is not None:
            self._decay_opt.set_lr(self.lr)
        if self._no_decay_opt is not None:
            self._no_decay_opt.set_lr(self.lr)

    def step(self, grads: dict[str, np.ndarray]) -> None:
        # Global L2 gradient clipping across ALL parameters before group updates
        total_sq = sum(float(np.sum(np.asarray(g, dtype=np.float64) ** 2)) for g in grads.values())
        gnorm = math.sqrt(total_sq)
        self.last_grad_norm = gnorm
        if self._max_grad_norm is not None and gnorm > float(self._max_grad_norm):
            clip = float(self._max_grad_norm) / (gnorm + 1e-6)
            scaled = {k: (np.asarray(v, dtype=np.float64) * clip).astype(v.dtype) for k, v in grads.items()}
        else:
            scaled = grads

        if self._decay_opt is not None:
            self._decay_opt.step({k: scaled[k] for k in self._decay_keys})
        if self._no_decay_opt is not None:
            self._no_decay_opt.step({k: scaled[k] for k in self._no_decay_keys})
        self.step_count += 1


# ---------------------------------------------------------------------------
# Exact float64 NumPy Reference Oracle
# ---------------------------------------------------------------------------


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _rope_f64(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Exact ``float64`` interleaved-pair RoPE matching ``sleek.autograd.rope``."""
    orig_shape = x.shape
    m_rows = int(math.prod(orig_shape[:-1]))
    c_cols = int(orig_shape[-1])
    t_len, h_len = cos.shape
    d_head = 2 * h_len
    n_heads = c_cols // d_head
    n_rep = m_rows // t_len
    xv = x.reshape(n_rep, t_len, n_heads, h_len, 2)
    cv = cos.reshape(1, t_len, 1, h_len)
    sv = sin.reshape(1, t_len, 1, h_len)
    xe, xo = xv[..., 0], xv[..., 1]
    y = np.empty_like(xv)
    y[..., 0] = cv * xe - sv * xo
    y[..., 1] = sv * xe + cv * xo
    return y.reshape(orig_shape)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def smol_forward_ref_f64(
    cfg: SmolPlaybookConfig,
    params: dict[str, np.ndarray],
    input_ids: np.ndarray,
    *,
    target_ids: np.ndarray | None = None,
    doc_ids: np.ndarray | None = None,
    rope_cos: np.ndarray | None = None,
    rope_sin: np.ndarray | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Independent ``float64`` NumPy reference oracle for SmolLM3 & Looped SmolLM3.

    Computes exact logits ``[B, T, V]``, per-token LSE, cross-entropy loss, Z-loss, total loss,
    and logit-norm stability diagnostics (``max_abs_lse``, ``lse_rms``, ``max_logit``).
    """
    inp = np.asarray(input_ids, dtype=np.int64)
    if inp.ndim == 1:
        b = inp.size // cfg.seq_len
        inp = inp.reshape(b, cfg.seq_len)
    b, t = inp.shape
    m = b * t
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    dh = cfg.head_dim
    gqa = hq // hkv

    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    cos64 = None if rope_cos is None else np.asarray(rope_cos, dtype=np.float64)
    sin64 = None if rope_sin is None else np.asarray(rope_sin, dtype=np.float64)

    # Build exact [B, T, T] boolean causal (+ optional intra-document) attention mask
    q_idx = np.arange(t, dtype=np.int64)[:, None]
    k_idx = np.arange(t, dtype=np.int64)[None, :]
    causal_mask = k_idx <= q_idx
    if doc_ids is not None:
        docs = np.asarray(doc_ids, dtype=np.int64).reshape(b, t)
        same_doc = docs[:, :, None] == docs[:, None, :]
        valid_mask = causal_mask[None, :, :] & same_doc
    else:
        valid_mask = np.broadcast_to(causal_mask[None, :, :], (b, t, t))

    x = p64["embed_weight"][inp.reshape(-1)]  # [M, D]
    scale = 1.0 / math.sqrt(float(dh))

    for layer_idx in cfg.execution_layer_indices():
        h = _rms_norm_f64(x, p64[f"l{layer_idx}_norm1"], cfg.rms_norm_eps)
        q = h @ p64[f"l{layer_idx}_wq"].T
        k = h @ p64[f"l{layer_idx}_wk"].T
        v = h @ p64[f"l{layer_idx}_wv"].T

        if cfg.qk_norm:
            q = _rms_norm_f64(q.reshape(m * hq, dh), p64[f"l{layer_idx}_q_norm"], cfg.rms_norm_eps).reshape(m, hq * dh)
            k = _rms_norm_f64(k.reshape(m * hkv, dh), p64[f"l{layer_idx}_k_norm"], cfg.rms_norm_eps).reshape(
                m, hkv * dh
            )

        if cfg.layer_uses_rope(layer_idx):
            if cos64 is None or sin64 is None:
                raise ValueError(f"oracle layer {layer_idx} requires rope_cos/rope_sin")
            q = _rope_f64(q, cos64, sin64)
            k = _rope_f64(k, cos64, sin64)

        q4 = q.reshape(b, t, hq, dh).transpose(0, 2, 1, 3)  # [B, Hq, T, Dh]
        k4 = k.reshape(b, t, hkv, dh).transpose(0, 2, 1, 3)  # [B, Hkv, T, Dh]
        v4 = v.reshape(b, t, hkv, dh).transpose(0, 2, 1, 3)

        k_exp = np.repeat(k4, gqa, axis=1)
        v_exp = np.repeat(v4, gqa, axis=1)

        scores = np.matmul(q4, np.swapaxes(k_exp, -1, -2)) * scale  # [B, Hq, T, T]
        scores = np.where(valid_mask[:, None, :, :], scores, -1e30)
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.where(valid_mask[:, None, :, :], np.exp(scores - mx), 0.0)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        attn_4d = np.matmul(probs, v_exp)  # [B, Hq, T, Dh]
        attn_2d = attn_4d.transpose(0, 2, 1, 3).reshape(m, hq * dh)
        x = x + attn_2d @ p64[f"l{layer_idx}_wo"].T

        h2 = _rms_norm_f64(x, p64[f"l{layer_idx}_norm2"], cfg.rms_norm_eps)
        gate = h2 @ p64[f"l{layer_idx}_wgate"].T
        up = h2 @ p64[f"l{layer_idx}_wup"].T
        mlp = (_silu_f64(gate) * up) @ p64[f"l{layer_idx}_wdown"].T
        x = x + mlp

    h_final = _rms_norm_f64(x, p64["final_norm"], cfg.rms_norm_eps)
    lm_w = p64["embed_weight"] if cfg.tie_word_embeddings else p64["lm_head_weight"]
    logits = (h_final @ lm_w.T).reshape(b, t, cfg.vocab_size)

    result: dict[str, Any] = {
        "hidden": h_final.reshape(b, t, cfg.hidden_size),
        "logits": logits,
    }
    if target_ids is not None:
        tgt = np.asarray(target_ids, dtype=np.int64).reshape(-1)
        lg2 = logits.reshape(m, cfg.vocab_size)
        valid = tgt != int(ignore_index)
        z_stats = z_loss_fwd_ref_f64(lg2, tgt, z_loss_coeff=cfg.z_loss_coeff, ignore_index=ignore_index)
        if np.any(valid):
            lse_v = z_stats["lse"][valid]
            nll = lse_v - lg2[valid, tgt[valid]]
            ce_loss = float(np.mean(nll))
        else:
            ce_loss = 0.0
        result.update(
            {
                "ce_loss": ce_loss,
                "z_loss": z_stats["mean_z_loss"],
                "loss": ce_loss + z_stats["mean_z_loss"],
                "lse_rms": z_stats["lse_rms"],
                "max_abs_lse": z_stats["max_abs_lse"],
                "max_logit": z_stats["max_logit"],
                "num_valid": z_stats["num_valid"],
            }
        )
    return result
