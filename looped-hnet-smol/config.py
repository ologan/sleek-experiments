# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration, Exact Parameter Accounting & Exact FLOPs/Byte Accounting for **Looped H-Net Smol**.

Supports all 6 controlled Round 104 architectures across 4 scales (``tiny_ci``, ``rtx_20m``,
``b200_60m``, ``smollm3_3b_plan``) and BOTH **Iso-Param** (<= 2% unique parameter spread) and
**Iso-FLOP** (<= 4% training FLOPs/raw-byte spread) experimental budgets:

  1. ``bpe_smol``         — Dense SmolLM3 ``3:1 RoPE:NoPE`` 4:1 GQA BPE baseline
  2. ``looped_bpe_smol``  — Weight-tied Looped SmolLM3 on BPE tokens (Axis 2 only)
  3. ``hnet1_smol``       — 1-stage H-Net (``m4/m4``, ``N=6``) + Dense SmolLM3 (Axis 1 only)
  4. ``hnet2_smol``       — 2-stage H-Net (``m4/m4 + m1/m1``, ``N=[3,3]->9x``) + Dense SmolLM3
  5. ``looped_hnet1_smol``— 1-stage H-Net + Looped SmolLM3 (Axis 1 x Axis 2)
  6. ``looped_hnet2_smol``— 2-stage H-Net + Looped SmolLM3 (9x spatial x recurrent depth)

Covers all 4 RQ2 depth-routing regimes (``fixed``, ``ouro``, ``fixed_prior``,
``entropy_coupled``) and all 6 RQ3 design/failure-mode ablation switches (prelude/coda layers,
TBPTT ``detach_prelude``, ``injection_mode``, ``core_lr_scale``, ``pos_mode``, ``m_cap_ratio``).

100% PyTorch-free, zero private ``sleek._*`` imports, Blackwell TMA 16-byte aligned.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

__all__ = [
    "BPE_BYTES_PER_TOKEN_BY_VOCAB",
    "BUDGETS",
    "CAUSAL_V3_DEPTH_MODES",
    "DEPTH_MODES",
    "INJECTION_MODES",
    "NONCAUSAL_LEGACY_DEPTH_MODES",
    "POS_MODES",
    "PRECISION_MODES",
    "PRESETS",
    "SCALES",
    "VARIANTS",
    "LoopedHNetConfig",
    "StageSpec",
    "build_iso_budget_table",
    "get_preset",
    "get_scale_presets",
]

VARIANTS: tuple[str, ...] = (
    "bpe_smol",
    "looped_bpe_smol",
    "hnet1_smol",
    "hnet2_smol",
    "looped_hnet1_smol",
    "looped_hnet2_smol",
)
SCALES: tuple[str, ...] = ("tiny_ci", "rtx_20m", "b200_60m", "smollm3_3b_plan")
BUDGETS: tuple[str, ...] = ("iso_param", "iso_flop")

NONCAUSAL_LEGACY_DEPTH_MODES: tuple[str, ...] = ("entropy_coupled", "entropy_coupled_v2")
CAUSAL_V3_DEPTH_MODES: tuple[str, ...] = ("fixed", "random_depth", "ouro_deep_sup", "causal_pchunk_depth")
DEPTH_MODES: tuple[str, ...] = (
    "fixed",
    "ouro",
    "fixed_prior",
    "entropy_coupled",
    "entropy_coupled_v2",
    "random_depth",
    "ouro_deep_sup",
    "causal_pchunk_depth",
)
INJECTION_MODES: tuple[str, ...] = ("none", "huginn", "loopformer")
POS_MODES: tuple[str, ...] = ("chunk_index_3_1", "byte_offset_3_1", "pure_nope", "all_rope")
PRECISION_MODES: tuple[str, ...] = ("bf16", "mxfp8_hybrid")

_VALID_PRIOR_STYLES: tuple[str, ...] = ("uniform", "geometric")
_VALID_OURO_DEEP_SUP_MODES: tuple[str, ...] = ("full", "two_step")
_VALID_STE_MODES: tuple[str, ...] = ("straight_through", "exact_c", "no_ste")
_VALID_RESIDUAL_INITS: tuple[str, ...] = ("small", "identity", "zero")
_VALID_LR_SCHEDULES: tuple[str, ...] = ("wsd", "cosine")
_VALID_WSD_DECAYS: tuple[str, ...] = ("1-sqrt", "cosine", "linear")
_VALID_OPT_MODES: tuple[str, ...] = ("adamw", "adamw_sr")
_VALID_DTYPES: tuple[str, ...] = ("float32", "bfloat16")

# Empirical validation bytes/token measured on mixed_val in Phase 1A (manifest.json)
BPE_BYTES_PER_TOKEN_BY_VOCAB: dict[int, float] = {
    256: 1.0,
    384: 2.0,
    4096: 2.8411,
    8192: 3.1802,
    128256: 4.15,
}


def _align_up(val: int, mult: int) -> int:
    m = max(1, int(mult))
    return ((int(val) + m - 1) // m) * m


def _normalized_prior_weights(r: int, *, style: str = "uniform", lam: float = 0.35) -> tuple[float, ...]:
    """Return normalized discrete depth prior weights summing to 1.0 over ``k = 0..r-1``."""
    rr = int(r)
    if rr <= 1:
        return (1.0,)
    if style == "uniform":
        w = 1.0 / float(rr)
        return tuple(w for _ in range(rr))
    if style == "geometric":
        p = min(max(float(lam), 1e-4), 0.9999)
        raw = [((1.0 - p) ** k) for k in range(rr)]
        s = sum(raw)
        return tuple(v / s for v in raw)
    raise ValueError(f"unsupported prior style {style!r}; expected one of {_VALID_PRIOR_STYLES}")


@dataclass(frozen=True)
class StageSpec:
    """Self-contained specification for one H-Net Mamba-2 + Dynamic Chunking stage."""

    stage_idx: int
    d_model: int
    d_next: int
    num_encoder_layers: int
    num_decoder_layers: int
    target_ratio: float
    max_chunks: int
    lr_multiplier: float
    ratio_loss_weight: float = 0.03
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    chunk_size: int = 32
    residual_proj_init: str = "small"
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02
    use_dechunk_norm: bool = True
    use_rmsnorm_gated: bool = False
    add_encoder_final_norm: bool = False
    use_pad_dimension: bool = False
    residual_proj_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.stage_idx < 0:
            raise ValueError(f"StageSpec.stage_idx must be >= 0, got {self.stage_idx}")
        if self.d_model <= 0 or self.d_next < self.d_model:
            raise ValueError(f"StageSpec requires 0 < d_model ({self.d_model}) <= d_next ({self.d_next})")
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ValueError(
                f"StageSpec requires >= 1 encoder/decoder layers, got "
                f"enc={self.num_encoder_layers}, dec={self.num_decoder_layers}"
            )
        if self.target_ratio <= 1.0:
            raise ValueError(f"StageSpec.target_ratio must be > 1.0, got {self.target_ratio}")
        if self.max_chunks < 1:
            raise ValueError(f"StageSpec.max_chunks must be >= 1, got {self.max_chunks}")
        if self.lr_multiplier <= 0.0:
            raise ValueError(f"StageSpec.lr_multiplier must be > 0, got {self.lr_multiplier}")
        if self.ratio_loss_weight < 0.0:
            raise ValueError(f"StageSpec.ratio_loss_weight must be >= 0, got {self.ratio_loss_weight}")
        if self.expand <= 0 or self.headdim <= 0 or (self.d_inner % self.headdim) != 0:
            raise ValueError(f"StageSpec: d_inner={self.d_inner} must be divisible by headdim={self.headdim}")
        if self.ngroups <= 0 or (self.nheads % self.ngroups) != 0:
            raise ValueError(f"StageSpec: nheads={self.nheads} must be divisible by ngroups={self.ngroups}")
        if self.d_state <= 0 or self.d_conv not in (2, 3, 4) or self.chunk_size <= 0:
            raise ValueError(
                f"StageSpec invalid Mamba-2 dims: d_state={self.d_state}, "
                f"d_conv={self.d_conv}, chunk_size={self.chunk_size}"
            )
        if self.residual_proj_init not in _VALID_RESIDUAL_INITS:
            raise ValueError(
                f"StageSpec.residual_proj_init must be in {_VALID_RESIDUAL_INITS}, got {self.residual_proj_init!r}"
            )
        if self.residual_proj_dtype not in _VALID_DTYPES:
            raise ValueError(
                f"StageSpec.residual_proj_dtype must be in {_VALID_DTYPES}, got {self.residual_proj_dtype!r}"
            )

    @property
    def d_inner(self) -> int:
        return int(self.d_model) * int(self.expand)

    @property
    def nheads(self) -> int:
        return self.d_inner // int(self.headdim)

    @property
    def d_conv_ch(self) -> int:
        return self.d_inner + 2 * int(self.ngroups) * int(self.d_state)

    @property
    def d_in_proj_zxbc(self) -> int:
        return self.d_inner + self.d_conv_ch

    @property
    def d_in_proj(self) -> int:
        return self.d_inner + self.d_conv_ch + self.nheads

    def mamba2_parameter_count(self) -> int:
        """Exact trainable parameter count of one Mamba-2 SSD block."""
        d = int(self.d_model)
        return (
            d  # norm_w
            + self.d_in_proj * d  # in_proj
            + self.d_conv_ch * int(self.d_conv)  # conv_w
            + self.d_conv_ch  # conv_b
            + self.nheads  # A_log
            + self.nheads  # D
            + self.nheads  # dt_bias
            + (self.d_inner if self.use_rmsnorm_gated else 0)  # ssd_norm_w
            + d * self.d_inner  # out_proj
        )

    def stage_parameter_count(self) -> int:
        """Exact trainable parameter count of this entire stage (Enc + Router + Chunk + DeChunk + Dec)."""
        d = int(self.d_model)
        m2 = self.mamba2_parameter_count()
        enc_dec = (int(self.num_encoder_layers) + int(self.num_decoder_layers)) * m2
        enc_norm = d if self.add_encoder_final_norm else 0
        router = 2 * d * d  # W_q, W_k
        pad_p = (int(self.d_next) - d) if (self.use_pad_dimension and int(self.d_next) > d) else 0
        dechunk = d * d + (d if self.use_dechunk_norm else 0)  # residual_proj (+ optional dechunk_norm_w)
        return enc_dec + enc_norm + router + pad_p + dechunk

    def mamba2_fwd_flops_per_token(self) -> float:
        """Analytical forward FLOPs per token for one Mamba-2 SSD block (linear + conv1d + SSD scan)."""
        d = float(self.d_model)
        d_in = float(self.d_in_proj)
        d_inner = float(self.d_inner)
        d_c = float(self.d_conv_ch)
        gn = float(self.ngroups * self.d_state)
        c_blk = float(self.chunk_size)
        n_st = float(self.d_state)
        lin = 2.0 * d * d_in + 2.0 * d * d_inner
        conv = 2.0 * d_c * float(self.d_conv)
        ssd = 2.0 * d_inner * (2.0 * n_st + c_blk) + 2.0 * gn * c_blk
        return lin + conv + ssd

    def stage_encoder_train_flops_per_in_token(self) -> float:
        """Analytical fwd+bwd training FLOPs per incoming token for encoder Mamba-2 + router."""
        d = float(self.d_model)
        enc_fwd = float(self.num_encoder_layers) * self.mamba2_fwd_flops_per_token()
        router_fwd = 2.0 * (2.0 * d * d)  # W_q, W_k
        return 3.0 * (enc_fwd + router_fwd)

    def stage_decoder_train_flops_per_in_token(self) -> float:
        """Analytical fwd+bwd training FLOPs per incoming token for DeChunk + decoder Mamba-2."""
        d = float(self.d_model)
        dec_fwd = float(self.num_decoder_layers) * self.mamba2_fwd_flops_per_token()
        dechunk_fwd = 2.0 * d * d  # residual_proj
        return 3.0 * (dec_fwd + dechunk_fwd)

    def stage_train_flops_per_in_token(self) -> float:
        """Analytical forward + backward training FLOPs per incoming token for this stage."""
        return self.stage_encoder_train_flops_per_in_token() + self.stage_decoder_train_flops_per_in_token()


@dataclass(frozen=True)
class LoopedHNetConfig:
    """Unified Round 104 configuration covering all 6 variants, 4 RQ2 regimes & 6 RQ3 ablations."""

    name: str
    variant: str
    scale: str

    # Core Transformer geometry (SmolLM3 3:1 RoPE:NoPE, 4:1 GQA, SwiGLU, Pre-RMSNorm)
    hidden_size: int
    num_core_layers: int = 4
    num_prelude_layers: int = 0
    num_coda_layers: int = 0
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    intermediate_size: int = 1024
    no_rope_layer_interval: int = 4
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 50_000.0
    vocab_size: int = 256
    tie_word_embeddings: bool = True
    init_std: float = 0.02
    residual_init_scale: bool = False
    eos_token_id: int = 2
    no_weight_decay_on_embeddings: bool = True
    add_main_final_norm: bool = True
    core_norm_after_slice: bool = False
    fix_core_final_norm_lr: bool = False
    use_sandwich_norm: bool = False
    use_step_embed: bool = False
    ste_mode: str = "straight_through"

    # Loop & RQ2 / RQ3 / R109-v3 switches
    loop_depth: int = 1
    train_loop_depth: int | None = None  # preserves trained param shapes when overriding r_test!
    depth_mode: str = "fixed"
    allow_noncausal_legacy: bool = False  # explicit quarantine guard for entropy_coupled(_v2)
    fixed_prior_style: str = "uniform"
    fixed_prior_lambda: float = 0.35
    ouro_prior_style: str = "uniform"
    ouro_prior_lambda: float = 0.35
    ouro_gate_bias_init: float = -1.0
    ouro_deep_sup_mode: str = "full"  # "full" (all r branches) or "two_step" (blended + sampled aux)
    ouro_deep_sup_aux_weight: float = 0.35
    ouro_gate_use_causal_router_feats: bool = True
    random_depth_min: int = 1
    random_depth_max: int | None = None
    causal_depth_p_weight: float = 0.65
    causal_depth_len_weight: float = 0.35
    entropy_temp: float = 0.15
    entropy_z_scale: float = 1.0
    residual_bypass_scale: float = 1.0
    byte_skip_scale: float | None = None  # v3 alias overriding residual_bypass_scale when set
    byte_skip_dropout_prob: float = 0.0
    byte_skip_dropout_seed: int = 0
    residual_proj_lr_scale: float = 1.0
    rope_pos_jitter: int = 0
    injection_mode: str = "huginn"
    inject_alpha: float = 1.0
    inject_beta: float = 1.0
    pos_mode: str = "chunk_index_3_1"
    bptt_steps: int | None = None
    detach_prelude: bool = True
    core_lr_scale: float = 1.0
    main_lr_multiplier: float = 1.0
    checkpoint_core: bool = False
    use_dynamic_doc_mask: bool = True
    split_dt_proj: bool = False
    reset_ssd_on_doc: bool = False
    keep_residual_2d: bool = True
    use_mxfp8_byte_proj: bool = False
    precision_mode: str = "bf16"
    mxfp8_keep_first_k: int = 2
    mxfp8_keep_last_k: int = 2
    stages: tuple[StageSpec, ...] = ()
    m_cap_ratio: float = 1.5

    # Empirical BPE compression for exact FLOPs/byte accounting
    bpe_bytes_per_token: float = 1.0

    # Training hyperparameters (WSD 1-sqrt + Playbook AdamW)
    seq_len: int = 1024
    max_position_embeddings: int = 4096
    batch_size: int = 4
    micro_steps: int = 1
    lr_schedule: str = "wsd"
    peak_lr: float = 6e-4
    min_lr: float = 0.0
    warmup_steps: int = 100
    total_steps: int = 2000
    wsd_decay_fraction: float = 0.15
    wsd_decay_style: str = "1-sqrt"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    z_loss_coeff: float = 1e-4
    mor_loss_weight: float = 0.01
    dtype: str = "bfloat16"
    optimizer_mode: str = "adamw"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("LoopedHNetConfig.name must be non-empty")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be in {VARIANTS}, got {self.variant!r}")
        if self.scale not in SCALES:
            raise ValueError(f"scale must be in {SCALES}, got {self.scale!r}")
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.num_core_layers < 1 or self.num_prelude_layers < 0 or self.num_coda_layers < 0:
            raise ValueError(
                f"invalid layer counts: pre={self.num_prelude_layers}, "
                f"core={self.num_core_layers}, coda={self.num_coda_layers}"
            )
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if (self.hidden_size % self.num_attention_heads) != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if (self.num_attention_heads % self.num_key_value_heads) != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if (self.head_dim % 2) != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.vocab_size <= 1 or self.seq_len <= 0:
            raise ValueError(f"invalid vocab_size={self.vocab_size} or seq_len={self.seq_len}")
        if self.max_position_embeddings < max(self.seq_len, self.main_seq_len):
            raise ValueError(
                f"max_position_embeddings ({self.max_position_embeddings}) must be >= seq_len ({self.seq_len})"
            )
        if self.no_rope_layer_interval < 0:
            raise ValueError(f"no_rope_layer_interval must be >= 0, got {self.no_rope_layer_interval}")
        if self.rms_norm_eps <= 0.0 or self.rope_theta <= 0.0 or self.init_std <= 0.0:
            raise ValueError("rms_norm_eps, rope_theta, and init_std must be positive")
        if not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(f"eos_token_id ({self.eos_token_id}) must be in [0, {self.vocab_size})")
        if self.ste_mode not in _VALID_STE_MODES:
            raise ValueError(f"ste_mode must be in {_VALID_STE_MODES}, got {self.ste_mode!r}")

        if self.loop_depth < 1:
            raise ValueError(f"loop_depth must be >= 1, got {self.loop_depth}")
        if self.train_loop_depth is not None and self.train_loop_depth < 1:
            raise ValueError(f"train_loop_depth must be >= 1 when set, got {self.train_loop_depth}")
        if self.depth_mode not in DEPTH_MODES:
            raise ValueError(f"depth_mode must be in {DEPTH_MODES}, got {self.depth_mode!r}")
        if self.depth_mode in NONCAUSAL_LEGACY_DEPTH_MODES and not self.allow_noncausal_legacy:
            raise ValueError(
                "entropy_coupled(_v2) leaks future chunk_ends and is quarantined as non-causal legacy; "
                "pass allow_noncausal_legacy=True only for audit regression tests."
            )
        if self.fixed_prior_style not in _VALID_PRIOR_STYLES:
            raise ValueError(f"fixed_prior_style must be in {_VALID_PRIOR_STYLES}, got {self.fixed_prior_style!r}")
        if self.ouro_prior_style not in _VALID_PRIOR_STYLES:
            raise ValueError(f"ouro_prior_style must be in {_VALID_PRIOR_STYLES}, got {self.ouro_prior_style!r}")
        if self.ouro_deep_sup_mode not in _VALID_OURO_DEEP_SUP_MODES:
            raise ValueError(
                f"ouro_deep_sup_mode must be in {_VALID_OURO_DEEP_SUP_MODES}, got {self.ouro_deep_sup_mode!r}"
            )
        if self.ouro_deep_sup_aux_weight < 0.0:
            raise ValueError(f"ouro_deep_sup_aux_weight must be >= 0, got {self.ouro_deep_sup_aux_weight}")
        if self.random_depth_min < 1:
            raise ValueError(f"random_depth_min must be >= 1, got {self.random_depth_min}")
        if self.random_depth_max is not None:
            if self.random_depth_max < self.random_depth_min:
                raise ValueError(
                    f"random_depth_max ({self.random_depth_max}) must be >= random_depth_min ({self.random_depth_min})"
                )
            if self.train_loop_depth is None and self.random_depth_max > self.loop_depth:
                raise ValueError(
                    f"random_depth_max ({self.random_depth_max}) must be <= loop_depth ({self.loop_depth})"
                )
        if self.depth_mode == "random_depth" and self.train_loop_depth is None and self.random_depth_min > self.loop_depth:
            raise ValueError(
                f"random_depth_min ({self.random_depth_min}) must be <= loop_depth ({self.loop_depth})"
            )
        if self.causal_depth_p_weight < 0.0 or self.causal_depth_len_weight < 0.0:
            raise ValueError("causal_depth_p_weight and causal_depth_len_weight must be >= 0")
        if (self.causal_depth_p_weight + self.causal_depth_len_weight) <= 0.0:
            raise ValueError("causal_depth_p_weight + causal_depth_len_weight must be > 0")
        if self.entropy_temp <= 0.0:
            raise ValueError(f"entropy_temp must be > 0, got {self.entropy_temp}")
        if self.entropy_z_scale <= 0.0:
            raise ValueError(f"entropy_z_scale must be > 0, got {self.entropy_z_scale}")
        if self.residual_bypass_scale < 0.0:
            raise ValueError(f"residual_bypass_scale must be >= 0, got {self.residual_bypass_scale}")
        if self.byte_skip_scale is not None and self.byte_skip_scale < 0.0:
            raise ValueError(f"byte_skip_scale must be >= 0 when set, got {self.byte_skip_scale}")
        if not (0.0 <= self.byte_skip_dropout_prob < 1.0):
            raise ValueError(f"byte_skip_dropout_prob must be in [0, 1), got {self.byte_skip_dropout_prob}")
        if self.residual_proj_lr_scale < 0.0:
            raise ValueError(f"residual_proj_lr_scale must be >= 0, got {self.residual_proj_lr_scale}")
        if self.use_mxfp8_byte_proj and not self.split_dt_proj:
            raise ValueError("use_mxfp8_byte_proj=True requires split_dt_proj=True")
        if self.precision_mode not in PRECISION_MODES:
            raise ValueError(f"precision_mode must be in {PRECISION_MODES}, got {self.precision_mode!r}")
        if int(self.mxfp8_keep_first_k) < 0 or int(self.mxfp8_keep_last_k) < 0:
            raise ValueError(
                f"mxfp8_keep_first_k ({self.mxfp8_keep_first_k}) and mxfp8_keep_last_k "
                f"({self.mxfp8_keep_last_k}) must be >= 0"
            )
        if self.rope_pos_jitter < 0:
            raise ValueError(f"rope_pos_jitter must be >= 0, got {self.rope_pos_jitter}")
        if self.injection_mode not in INJECTION_MODES:
            raise ValueError(f"injection_mode must be in {INJECTION_MODES}, got {self.injection_mode!r}")
        if self.pos_mode not in POS_MODES:
            raise ValueError(f"pos_mode must be in {POS_MODES}, got {self.pos_mode!r}")
        if self.bptt_steps is not None and not (1 <= self.bptt_steps <= self.loop_depth):
            raise ValueError(f"bptt_steps ({self.bptt_steps}) must be in [1, loop_depth={self.loop_depth}]")
        if self.core_lr_scale <= 0.0 or self.main_lr_multiplier <= 0.0:
            raise ValueError("core_lr_scale and main_lr_multiplier must be positive")
        if self.m_cap_ratio <= 0.0 or self.bpe_bytes_per_token <= 0.0:
            raise ValueError("m_cap_ratio and bpe_bytes_per_token must be positive")

        if self.lr_schedule not in _VALID_LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be in {_VALID_LR_SCHEDULES}, got {self.lr_schedule!r}")
        if self.wsd_decay_style not in _VALID_WSD_DECAYS:
            raise ValueError(f"wsd_decay_style must be in {_VALID_WSD_DECAYS}, got {self.wsd_decay_style!r}")
        if not (0.0 < self.wsd_decay_fraction <= 1.0):
            raise ValueError(f"wsd_decay_fraction must be in (0, 1], got {self.wsd_decay_fraction}")
        if self.optimizer_mode not in _VALID_OPT_MODES:
            raise ValueError(f"optimizer_mode must be in {_VALID_OPT_MODES}, got {self.optimizer_mode!r}")
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be in {_VALID_DTYPES}, got {self.dtype!r}")
        if self.batch_size < 1 or self.micro_steps < 1:
            raise ValueError("batch_size and micro_steps must be >= 1")
        if self.peak_lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.peak_lr:
            raise ValueError(f"invalid LR bounds: peak_lr={self.peak_lr}, min_lr={self.min_lr}")
        if self.warmup_steps < 0 or self.total_steps < 1:
            raise ValueError(f"invalid step counts: warmup={self.warmup_steps}, total={self.total_steps}")
        if self.z_loss_coeff < 0.0 or self.mor_loss_weight < 0.0:
            raise ValueError("z_loss_coeff and mor_loss_weight must be >= 0")

        expected_stages = {
            "bpe_smol": 0,
            "looped_bpe_smol": 0,
            "hnet1_smol": 1,
            "looped_hnet1_smol": 1,
            "hnet2_smol": 2,
            "looped_hnet2_smol": 2,
        }[self.variant]
        if len(self.stages) != expected_stages:
            raise ValueError(f"variant {self.variant!r} expects {expected_stages} stages, got {len(self.stages)}")
        if expected_stages > 0 and self.vocab_size != 256:
            raise ValueError(f"hierarchical byte variant {self.variant!r} requires vocab_size=256, got {self.vocab_size}")

        prev_len = int(self.seq_len)
        for i, st in enumerate(self.stages):
            if st.stage_idx != i:
                raise ValueError(f"stages[{i}].stage_idx must be {i}, got {st.stage_idx}")
            if st.max_chunks > prev_len:
                raise ValueError(f"stages[{i}].max_chunks ({st.max_chunks}) exceeds incoming seq_len ({prev_len})")
            expected_d_next = self.stages[i + 1].d_model if (i + 1 < len(self.stages)) else self.hidden_size
            if st.d_next != expected_d_next:
                raise ValueError(
                    f"stages[{i}].d_next ({st.d_next}) != expected next width ({expected_d_next})"
                )
            prev_len = int(st.max_chunks)

        if self.precision_mode == "mxfp8_hybrid" and self.stages and not self.split_dt_proj:
            any_stage_mx8 = any(
                self.stage_encoder_layer_uses_mxfp8(si, li)
                for si, st in enumerate(self.stages)
                for li in range(int(st.num_encoder_layers))
            ) or any(
                self.stage_decoder_layer_uses_mxfp8(si, li)
                for si, st in enumerate(self.stages)
                for li in range(int(st.num_decoder_layers))
            )
            if any_stage_mx8:
                raise ValueError(
                    "precision_mode='mxfp8_hybrid' with MXFP8 Mamba-2 byte layers requires split_dt_proj=True"
                )

    # ------------------------------------------------------------------
    # Derived Geometry & Schedule Properties
    # ------------------------------------------------------------------

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def is_hierarchical(self) -> bool:
        return len(self.stages) > 0

    @property
    def is_byte_level(self) -> bool:
        return self.is_hierarchical or self.vocab_size == 256

    @property
    def is_looped(self) -> bool:
        return self.effective_train_loop_depth > 1 or self.loop_depth > 1

    @property
    def effective_train_loop_depth(self) -> int:
        return int(self.loop_depth if self.train_loop_depth is None else self.train_loop_depth)

    @property
    def has_input_injection(self) -> bool:
        return self.effective_train_loop_depth > 1 and self.injection_mode != "none"

    @property
    def has_loopformer_scalars(self) -> bool:
        return self.effective_train_loop_depth > 1 and self.injection_mode == "loopformer"

    @property
    def has_ouro_gate(self) -> bool:
        return self.effective_train_loop_depth > 1 and self.depth_mode in ("ouro", "ouro_deep_sup")

    @property
    def has_ouro_causal_router_feats(self) -> bool:
        return (
            self.has_ouro_gate
            and self.depth_mode == "ouro_deep_sup"
            and self.is_hierarchical
            and bool(self.ouro_gate_use_causal_router_feats)
        )

    @property
    def effective_random_depth_min(self) -> int:
        return min(int(self.random_depth_min), int(self.loop_depth))

    @property
    def effective_random_depth_max(self) -> int:
        hi = int(self.loop_depth) if self.random_depth_max is None else min(int(self.random_depth_max), int(self.loop_depth))
        return max(self.effective_random_depth_min, hi)

    @property
    def effective_residual_bypass_scale(self) -> float:
        if self.byte_skip_scale is not None:
            return float(self.byte_skip_scale)
        return float(self.residual_bypass_scale)

    @property
    def stage_ratio_loss_weights(self) -> tuple[float, ...]:
        return tuple(float(st.ratio_loss_weight) for st in self.stages)

    @property
    def main_seq_len(self) -> int:
        return int(self.stages[-1].max_chunks) if self.stages else int(self.seq_len)

    @property
    def num_unique_transformer_layers(self) -> int:
        return int(self.num_prelude_layers) + int(self.num_core_layers) + int(self.num_coda_layers)

    @property
    def effective_transformer_depth(self) -> int:
        return int(self.num_prelude_layers) + int(self.loop_depth) * int(self.num_core_layers) + int(self.num_coda_layers)

    @property
    def total_residual_depth(self) -> int:
        """Total residual blocks across all enc/dec Mamba-2 stages + effective Transformer core."""
        mamba_layers = sum(int(st.num_encoder_layers) + int(st.num_decoder_layers) for st in self.stages)
        tr_layers = (
            int(self.num_prelude_layers)
            + int(self.effective_train_loop_depth) * int(self.num_core_layers)
            + int(self.num_coda_layers)
        )
        return max(1, mamba_layers + tr_layers)

    @property
    def residual_init_multiplier(self) -> float:
        """Opt-in GPT-2/Mamba-2 ``1 / sqrt(2 * total_residual_depth)`` residual output-proj scale."""
        if not self.residual_init_scale:
            return 1.0
        return 1.0 / math.sqrt(2.0 * float(self.total_residual_depth))

    @property
    def effective_bptt_steps(self) -> int:
        return int(self.loop_depth) if self.bptt_steps is None else int(self.bptt_steps)

    @property
    def is_truncated_bptt(self) -> bool:
        return self.effective_bptt_steps < int(self.loop_depth)

    @property
    def total_target_compression(self) -> float:
        prod = 1.0
        for st in self.stages:
            prod *= float(st.target_ratio)
        return prod

    @property
    def effective_no_rope_interval(self) -> int:
        if self.pos_mode == "pure_nope":
            return 1
        if self.pos_mode == "all_rope":
            return 0
        return int(self.no_rope_layer_interval)

    def section_layer_uses_rope(self, section: str, local_idx: int) -> bool:
        """Exact RoPE/NoPE schedule respecting ``pos_mode`` and preserving ``[R,R,R,N]`` on the 4L core."""
        if section == "prelude":
            limit = int(self.num_prelude_layers)
        elif section == "core":
            limit = int(self.num_core_layers)
        elif section == "coda":
            limit = int(self.num_coda_layers)
        else:
            raise ValueError(f"unknown section {section!r}; expected 'prelude', 'core', or 'coda'")
        if not (0 <= local_idx < limit):
            raise IndexError(f"{section} layer_idx {local_idx} out of range [0, {limit})")
        interval = self.effective_no_rope_interval
        if interval == 0:
            return True
        if interval == 1:
            return False
        return ((int(local_idx) + 1) % interval) != 0

    def prelude_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("prelude", i) for i in range(self.num_prelude_layers))

    def core_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("core", i) for i in range(self.num_core_layers))

    def coda_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("coda", i) for i in range(self.num_coda_layers))

    def any_uses_rope(self) -> bool:
        return any(self.prelude_rope_schedule()) or any(self.core_rope_schedule()) or any(self.coda_rope_schedule())

    def fixed_prior_weights(self, r: int | None = None) -> tuple[float, ...]:
        rr = self.loop_depth if r is None else int(r)
        return _normalized_prior_weights(rr, style=self.fixed_prior_style, lam=self.fixed_prior_lambda)

    def ouro_prior_weights(self, r: int | None = None) -> tuple[float, ...]:
        rr = self.loop_depth if r is None else int(r)
        return _normalized_prior_weights(rr, style=self.ouro_prior_style, lam=self.ouro_prior_lambda)

    # ------------------------------------------------------------------
    # Effective-Depth MXFP8 Hybrid Precision Policy
    # ------------------------------------------------------------------

    def stage_encoder_layer_uses_mxfp8(self, stage_idx: int, layer_idx: int) -> bool:
        """Whether stage ``stage_idx`` encoder Mamba-2 layer ``layer_idx`` uses MXFP8 projections."""
        if self.use_mxfp8_byte_proj:
            return True
        if self.precision_mode != "mxfp8_hybrid":
            return False
        enc_pos = sum(int(st.num_encoder_layers) for st in self.stages[: int(stage_idx)]) + int(layer_idx)
        return enc_pos >= int(self.mxfp8_keep_first_k)

    def stage_decoder_layer_uses_mxfp8(self, stage_idx: int, layer_idx: int) -> bool:
        """Whether stage ``stage_idx`` decoder Mamba-2 layer ``layer_idx`` uses MXFP8 projections."""
        if self.use_mxfp8_byte_proj:
            return True
        if self.precision_mode != "mxfp8_hybrid":
            return False
        n_dec = int(self.stages[int(stage_idx)].num_decoder_layers)
        dec_from_end = sum(int(st.num_decoder_layers) for st in self.stages[: int(stage_idx)]) + (
            n_dec - 1 - int(layer_idx)
        )
        return dec_from_end >= int(self.mxfp8_keep_last_k)

    def core_block_uses_mxfp8(self, eff_idx: int, eff_depth: int | None = None) -> bool:
        """Whether unrolled core Transformer block ``eff_idx`` uses ``ag.mxfp8_linear``.

        For non-hierarchical models (BPE / Looped BPE), protects the first ``mxfp8_keep_first_k``
        and last ``mxfp8_keep_last_k`` effective unrolled blocks in BF16.
        For hierarchical models (H-Net / Looped H-Net), outer byte encoder/decoder Mamba-2 layers
        absorb the model's first/last layers, so once ``total_enc >= keep_first_k`` and
        ``total_dec >= keep_last_k``, every main Transformer core block executes in MXFP8.
        """
        if self.precision_mode != "mxfp8_hybrid":
            return False
        depth = int(self.effective_transformer_depth if eff_depth is None else eff_depth)
        idx = int(eff_idx)
        if self.is_hierarchical:
            total_enc = sum(int(st.num_encoder_layers) for st in self.stages)
            total_dec = sum(int(st.num_decoder_layers) for st in self.stages)
            keep_first_core = max(0, int(self.mxfp8_keep_first_k) - total_enc)
            keep_last_core = max(0, int(self.mxfp8_keep_last_k) - total_dec)
            return keep_first_core <= idx < (depth - keep_last_core)
        return int(self.mxfp8_keep_first_k) <= idx < (depth - int(self.mxfp8_keep_last_k))

    # ------------------------------------------------------------------
    # Blackwell TMA 16-Byte Alignment Audit
    # ------------------------------------------------------------------

    def check_blackwell_alignment(self) -> tuple[bool, list[str]]:
        """Validate Blackwell TMA 16-byte BF16 alignment invariants."""
        issues: list[str] = []
        if (self.hidden_size % 8) != 0:
            issues.append(f"hidden_size ({self.hidden_size}) not divisible by 8")
        if (self.intermediate_size % 8) != 0:
            issues.append(f"intermediate_size ({self.intermediate_size}) not divisible by 8")
        if (self.vocab_size % 8) != 0:
            issues.append(f"vocab_size ({self.vocab_size}) not divisible by 8")
        if ((self.num_key_value_heads * self.head_dim) % 8) != 0:
            issues.append(f"kv_proj width ({self.num_key_value_heads * self.head_dim}) not divisible by 8")
        if self.scale in ("rtx_20m", "b200_60m", "smollm3_3b_plan"):
            if (self.hidden_size % 64) != 0:
                issues.append(f"hidden_size ({self.hidden_size}) not divisible by 64 for scale={self.scale}")
            if self.head_dim not in (64, 128):
                issues.append(f"head_dim ({self.head_dim}) must be 64 or 128 for scale={self.scale}")
        if self.precision_mode == "mxfp8_hybrid":
            eff_d = self.effective_transformer_depth
            if any(self.core_block_uses_mxfp8(i, eff_d) for i in range(eff_d)):
                if (self.hidden_size % 32) != 0:
                    issues.append(f"hidden_size ({self.hidden_size}) not divisible by 32 for MXFP8")
                if (self.intermediate_size % 32) != 0:
                    issues.append(f"intermediate_size ({self.intermediate_size}) not divisible by 32 for MXFP8")
                if ((self.num_key_value_heads * self.head_dim) % 32) != 0:
                    issues.append(
                        f"kv_proj width ({self.num_key_value_heads * self.head_dim}) not divisible by 32 for MXFP8"
                    )
        for st in self.stages:
            if (st.d_model % 8) != 0:
                issues.append(f"stage {st.stage_idx} d_model ({st.d_model}) not divisible by 8")
            if (st.d_inner % 8) != 0:
                issues.append(f"stage {st.stage_idx} d_inner ({st.d_inner}) not divisible by 8")
            if (st.nheads % 8) != 0:
                issues.append(f"stage {st.stage_idx} nheads ({st.nheads}) not divisible by 8")
            if (st.d_in_proj % 8) != 0:
                issues.append(f"stage {st.stage_idx} d_in_proj ({st.d_in_proj}) not divisible by 8")
            if self.split_dt_proj and (st.d_in_proj_zxbc % 8) != 0:
                issues.append(f"stage {st.stage_idx} d_in_proj_zxbc ({st.d_in_proj_zxbc}) not divisible by 8")
            stage_has_mx8 = bool(self.use_mxfp8_byte_proj) or (
                self.precision_mode == "mxfp8_hybrid"
                and (
                    any(self.stage_encoder_layer_uses_mxfp8(st.stage_idx, li) for li in range(st.num_encoder_layers))
                    or any(self.stage_decoder_layer_uses_mxfp8(st.stage_idx, li) for li in range(st.num_decoder_layers))
                )
            )
            if stage_has_mx8:
                if (st.d_model % 32) != 0:
                    issues.append(f"stage {st.stage_idx} d_model ({st.d_model}) not divisible by 32 for MXFP8")
                if (st.d_inner % 32) != 0:
                    issues.append(f"stage {st.stage_idx} d_inner ({st.d_inner}) not divisible by 32 for MXFP8")
                if (st.d_in_proj_zxbc % 32) != 0:
                    issues.append(
                        f"stage {st.stage_idx} d_in_proj_zxbc ({st.d_in_proj_zxbc}) not divisible by 32 for MXFP8"
                    )
        return (len(issues) == 0), issues

    # ------------------------------------------------------------------
    # Exact Parameter Count Breakdown
    # ------------------------------------------------------------------

    def per_transformer_layer_parameter_count(self) -> int:
        d = int(self.hidden_size)
        hq_d = int(self.num_attention_heads) * self.head_dim
        hkv_d = int(self.num_key_value_heads) * self.head_dim
        inter = int(self.intermediate_size)
        attn = (hq_d * d) + 2 * (hkv_d * d) + (d * hq_d)
        qk = (2 * self.head_dim) if self.qk_norm else 0
        mlp = 3 * inter * d
        norms = (4 * d) if self.use_sandwich_norm else (2 * d)
        return attn + qk + mlp + norms

    def param_count_breakdown(self) -> dict[str, int]:
        """Exact unique trainable parameter count broken down by architectural component.

        Guaranteed to match ``sum(math.prod(sh) for sh, _ in model.param_specs().values())`` exactly!
        """
        d = int(self.hidden_size)
        d_in = int(self.stages[0].d_model) if self.stages else d
        mult = 1 if self.tie_word_embeddings else 2
        embedding = mult * int(self.vocab_size) * d_in + d_in  # embed (+ untied lm_head) + final_norm
        byte_stages = sum(st.stage_parameter_count() for st in self.stages)
        per_layer = self.per_transformer_layer_parameter_count()
        prelude = int(self.num_prelude_layers) * per_layer
        coda = int(self.num_coda_layers) * per_layer

        core_blocks = int(self.num_core_layers) * per_layer
        adapt_norm = d if self.has_input_injection else 0
        loopformer_scalars = (2 * self.effective_train_loop_depth) if self.has_loopformer_scalars else 0
        step_embed = (self.effective_train_loop_depth * d) if self.use_step_embed else 0
        main_final_norm_dim = (
            int(self.stages[-1].d_model) if (self.is_hierarchical and self.core_norm_after_slice) else d
        )
        main_final_norm = main_final_norm_dim if (self.is_hierarchical and self.add_main_final_norm) else 0
        core = core_blocks + adapt_norm + loopformer_scalars + step_embed + main_final_norm

        if self.has_ouro_causal_router_feats:
            exit_gate = d + 3  # w_gate[d] + b_gate[1] + w_p[1] + w_l[1]
        elif self.has_ouro_gate:
            exit_gate = d + 1
        else:
            exit_gate = 0
        total = embedding + byte_stages + prelude + core + coda + exit_gate
        return {
            "embedding": embedding,
            "byte_stages": byte_stages,
            "prelude": prelude,
            "core": core,
            "coda": coda,
            "exit_gate": exit_gate,
            "total": total,
        }

    def parameter_count(self) -> int:
        return self.param_count_breakdown()["total"]

    # ------------------------------------------------------------------
    # Exact Forward + Backward Training FLOPs per Raw UTF-8 Byte
    # ------------------------------------------------------------------

    def _effective_decode_branches(self) -> int:
        """Number of Coda + Stage-Decoder + LM-head branches evaluated per forward pass."""
        if self.depth_mode == "ouro_deep_sup" and int(self.loop_depth) >= 2:
            if self.ouro_deep_sup_mode == "two_step":
                return 2
            return int(self.loop_depth)
        return 1

    def flops_per_byte(
        self,
        *,
        bpe_bytes_per_token: float | None = None,
        include_attention: bool = True,
        account_for_tbptt: bool = False,
    ) -> dict[str, float]:
        """Exact analytical forward + backward training FLOPs per raw UTF-8 byte (theoretical).

        Accounts for:
          - BPE compression (``bpe_bytes_per_token``: e.g. 2.8411 for ``mixed_v4096``,
            3.1802 for ``mixed_v8192``)
          - H-Net expected compression ``N_total`` (6.0 for 1-stage, 9.0 for 2-stage)
          - Mamba-2 SSD linear + conv1d + chunk scan FLOPs per byte at each stage
          - Coarse Transformer linear (``6 * N_active``) + causal self-attention
            (``6 * Hq * Dh * M`` fwd+bwd per chunk) across ``Prelude + r * Core + branches * Coda``
          - Multi-branch per-step supervision overhead for ``depth_mode="ouro_deep_sup"``
          - Optional TBPTT backward reduction (forward executes ``r`` loops, backward executes ``k``)
        """
        d = float(self.hidden_size)
        hq_d = float(self.num_attention_heads * self.head_dim)
        hkv_d = float(self.num_key_value_heads * self.head_dim)
        inter = float(self.intermediate_size)
        per_layer_lin = d * (2.0 * hq_d + 2.0 * hkv_d) + 3.0 * d * inter

        dec_branches = float(self._effective_decode_branches())
        fwd_layers = float(
            int(self.num_prelude_layers)
            + int(self.loop_depth) * int(self.num_core_layers)
            + dec_branches * float(self.num_coda_layers)
        )
        if account_for_tbptt and self.is_truncated_bptt:
            bwd_pre = 0.0 if (self.detach_prelude or not self.has_input_injection) else float(self.num_prelude_layers)
            bwd_layers = bwd_pre + float(self.effective_bptt_steps * self.num_core_layers) + dec_branches * float(
                self.num_coda_layers
            )
        else:
            bwd_layers = fwd_layers

        lin_mult = 2.0 * fwd_layers + 4.0 * bwd_layers
        attn_mult = (2.0 * fwd_layers + 4.0 * bwd_layers) if include_attention else 0.0

        if not self.is_hierarchical:
            bpt = float(self.bpe_bytes_per_token if bpe_bytes_per_token is None else bpe_bytes_per_token)
            seq_m = float(self.seq_len)
            core_lin = (lin_mult * per_layer_lin) / bpt
            core_attn = (attn_mult * hq_d * seq_m) / bpt
            lm_head = (dec_branches * 6.0 * float(self.vocab_size) * d) / bpt
            exit_gate_f = (6.0 * float(self.loop_depth - 1) * d / bpt) if self.has_ouro_gate else 0.0
            total = core_lin + core_attn + lm_head + exit_gate_f
            return {
                "byte_stages": 0.0,
                "core_linear": core_lin,
                "core_attention": core_attn,
                "lm_head": lm_head,
                "exit_gate": exit_gate_f,
                "total": total,
                "mflops_per_byte": total / 1e6,
                "bytes_per_main_unit": bpt,
                "expected_main_len": seq_m,
            }

        d0 = float(self.stages[0].d_model)
        lm_head = dec_branches * 6.0 * float(self.vocab_size) * d0
        stage_flops = 0.0
        comp = 1.0
        for st in self.stages:
            enc_f = st.stage_encoder_train_flops_per_in_token()
            dec_f = dec_branches * st.stage_decoder_train_flops_per_in_token()
            stage_flops += (enc_f + dec_f) / comp
            comp *= float(st.target_ratio)

        expected_main_len = float(self.seq_len) / comp
        core_lin = (lin_mult * per_layer_lin) / comp
        core_attn = (attn_mult * hq_d * expected_main_len) / comp
        exit_gate_f = (6.0 * float(self.loop_depth - 1) * d / comp) if self.has_ouro_gate else 0.0
        total = stage_flops + core_lin + core_attn + lm_head + exit_gate_f
        return {
            "byte_stages": stage_flops,
            "core_linear": core_lin,
            "core_attention": core_attn,
            "lm_head": lm_head,
            "exit_gate": exit_gate_f,
            "total": total,
            "mflops_per_byte": total / 1e6,
            "bytes_per_main_unit": comp,
            "expected_main_len": expected_main_len,
        }

    def actual_gpu_flops_per_byte(
        self,
        *,
        bpe_bytes_per_token: float | None = None,
        include_attention: bool = True,
        account_for_tbptt: bool = False,
    ) -> dict[str, float]:
        """Exact actual executed GPU fwd+bwd training FLOPs per raw byte including static ``M_cap`` padding.

        Unlike ``flops_per_byte()`` (which divides coarse core GEMMs & attention by theoretical
        ``target_ratio``), this counts the full padded static ``[B, M_cap, D]`` tensors actually
        executed inside Sleek's captured ``CUDAGraph`` (including stage-1 ``stages[0].max_chunks``
        padding on 2-stage H-Nets and multi-branch decoding in ``ouro_deep_sup``).
        """
        theo = self.flops_per_byte(
            bpe_bytes_per_token=bpe_bytes_per_token,
            include_attention=include_attention,
            account_for_tbptt=account_for_tbptt,
        )
        if not self.is_hierarchical:
            out = dict(theo)
            out["executed_main_len"] = float(self.seq_len)
            out["actual_bytes_per_main_unit"] = float(theo["bytes_per_main_unit"])
            out["padding_overhead_ratio"] = 1.0
            return out

        d = float(self.hidden_size)
        hq_d = float(self.num_attention_heads * self.head_dim)
        hkv_d = float(self.num_key_value_heads * self.head_dim)
        inter = float(self.intermediate_size)
        per_layer_lin = d * (2.0 * hq_d + 2.0 * hkv_d) + 3.0 * d * inter

        dec_branches = float(self._effective_decode_branches())
        fwd_layers = float(
            int(self.num_prelude_layers)
            + int(self.loop_depth) * int(self.num_core_layers)
            + dec_branches * float(self.num_coda_layers)
        )
        if account_for_tbptt and self.is_truncated_bptt:
            bwd_pre = 0.0 if (self.detach_prelude or not self.has_input_injection) else float(self.num_prelude_layers)
            bwd_layers = bwd_pre + float(self.effective_bptt_steps * self.num_core_layers) + dec_branches * float(
                self.num_coda_layers
            )
        else:
            bwd_layers = fwd_layers

        lin_mult = 2.0 * fwd_layers + 4.0 * bwd_layers
        attn_mult = (2.0 * fwd_layers + 4.0 * bwd_layers) if include_attention else 0.0

        seq_f = float(self.seq_len)
        d0 = float(self.stages[0].d_model)
        lm_head = dec_branches * 6.0 * float(self.vocab_size) * d0

        stage_flops = 0.0
        in_len = seq_f
        for st in self.stages:
            scale_in = in_len / seq_f  # exact executed tokens per raw byte entering this stage
            enc_f = st.stage_encoder_train_flops_per_in_token()
            dec_f = dec_branches * st.stage_decoder_train_flops_per_in_token()
            stage_flops += (enc_f + dec_f) * scale_in
            in_len = float(st.max_chunks)

        m_cap = float(self.main_seq_len)
        core_scale = m_cap / seq_f  # actual executed padded core tokens per raw byte
        actual_comp = seq_f / m_cap
        core_lin = (lin_mult * per_layer_lin) * core_scale
        core_attn = (attn_mult * hq_d * m_cap) * core_scale
        exit_gate_f = (6.0 * float(self.loop_depth - 1) * d * core_scale) if self.has_ouro_gate else 0.0
        total = stage_flops + core_lin + core_attn + lm_head + exit_gate_f
        theo_total = max(float(theo["total"]), 1e-12)
        return {
            "byte_stages": stage_flops,
            "core_linear": core_lin,
            "core_attention": core_attn,
            "lm_head": lm_head,
            "exit_gate": exit_gate_f,
            "total": total,
            "mflops_per_byte": total / 1e6,
            "bytes_per_main_unit": actual_comp,
            "actual_bytes_per_main_unit": actual_comp,
            "expected_main_len": float(theo["expected_main_len"]),
            "executed_main_len": m_cap,
            "padding_overhead_ratio": total / theo_total,
        }

    # ------------------------------------------------------------------
    # Controlled Overrides & RQ3 Helpers
    # ------------------------------------------------------------------

    def with_stage_ratio_loss_weights(self, weights: float | Sequence[float]) -> LoopedHNetConfig:
        """Apply ``ratio_loss_weight`` across ALL H-Net stages (scalar broadcast or per-stage sequence)."""
        if not self.stages:
            if not isinstance(weights, (int, float)) and len(weights) > 0:
                raise ValueError(
                    f"variant {self.variant!r} has 0 stages, cannot apply per-stage weights {list(weights)!r}"
                )
            return self
        if isinstance(weights, (int, float)):
            w_vals = [float(weights)] * len(self.stages)
        else:
            w_vals = [float(v) for v in weights]
            if len(w_vals) != len(self.stages):
                raise ValueError(
                    f"stage_ratio_loss_weight sequence length ({len(w_vals)}) != num_stages ({len(self.stages)})"
                )
        new_stages = tuple(replace(st, ratio_loss_weight=w) for st, w in zip(self.stages, w_vals, strict=True))
        return replace(self, stages=new_stages)

    def with_overrides(self, **kwargs: Any) -> LoopedHNetConfig:
        """Return a copy with controlled overrides (1-variable-at-a-time ablation discipline).

        Supports ``stage_ratio_loss_weight`` / ``stage_ratio_loss_weights`` and stage-level
        Cartesia v4 broadcast flags (``use_dechunk_norm``, ``use_rmsnorm_gated``,
        ``add_encoder_final_norm``, ``use_pad_dimension``, ``residual_proj_dtype``,
        ``residual_proj_init``, ``ratio_loss_weight``) cleanly alongside dataclass fields.
        """
        kw = dict(kwargs)
        has_single = "stage_ratio_loss_weight" in kw
        has_plural = "stage_ratio_loss_weights" in kw
        if has_single and has_plural:
            raise ValueError("Specify only one of stage_ratio_loss_weight or stage_ratio_loss_weights")
        stage_rlw = kw.pop("stage_ratio_loss_weight", None)
        if has_plural:
            stage_rlw = kw.pop("stage_ratio_loss_weights")

        stage_broadcast_keys = (
            "use_dechunk_norm",
            "use_rmsnorm_gated",
            "add_encoder_final_norm",
            "use_pad_dimension",
            "residual_proj_dtype",
            "residual_proj_init",
            "ratio_loss_weight",
        )
        stage_ov: dict[str, Any] = {}
        for sk in stage_broadcast_keys:
            if sk in kw:
                stage_ov[sk] = kw.pop(sk)

        cfg = replace(self, **kw) if kw else self
        if stage_ov and cfg.stages:
            cfg = replace(cfg, stages=tuple(replace(st, **stage_ov) for st in cfg.stages))
        if has_single or has_plural:
            if stage_rlw is None:
                raise ValueError("stage_ratio_loss_weight(s) cannot be None")
            cfg = cfg.with_stage_ratio_loss_weights(stage_rlw)
        return cfg

    def with_m_cap_ratio(self, m_cap_ratio: float, *, align: int = 16) -> LoopedHNetConfig:
        """Recompute per-stage ``max_chunks`` for RQ3f capacity-pressure ablations."""
        ratio = float(m_cap_ratio)
        if ratio <= 0.0:
            raise ValueError(f"m_cap_ratio must be > 0, got {ratio}")
        if not self.stages:
            return replace(self, m_cap_ratio=ratio)
        new_stages: list[StageSpec] = []
        prev_len = int(self.seq_len)
        for st in self.stages:
            raw_cap = math.ceil((float(prev_len) / float(st.target_ratio)) * ratio)
            cap = min(prev_len, max(align, _align_up(raw_cap, align)))
            new_stages.append(replace(st, max_chunks=cap))
            prev_len = cap
        return replace(self, stages=tuple(new_stages), m_cap_ratio=ratio)

    def with_eval_loop_depth(
        self,
        r_test: int,
        *,
        include_z_loss: bool = False,
        name: str | None = None,
    ) -> LoopedHNetConfig:
        """Build a test-time loop-depth override sharing 100% identical parameter shapes."""
        return replace(
            self,
            name=(f"{self.name}_r{int(r_test)}" if name is None else name),
            loop_depth=int(r_test),
            train_loop_depth=self.effective_train_loop_depth,
            bptt_steps=None,
            z_loss_coeff=(self.z_loss_coeff if include_z_loss else 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["head_dim"] = self.head_dim
        out["gqa_ratio"] = self.gqa_ratio
        out["main_seq_len"] = self.main_seq_len
        out["num_unique_transformer_layers"] = self.num_unique_transformer_layers
        out["effective_transformer_depth"] = self.effective_transformer_depth
        out["param_breakdown"] = self.param_count_breakdown()
        out["flops_per_byte"] = self.flops_per_byte()
        out["actual_gpu_flops_per_byte"] = self.actual_gpu_flops_per_byte()
        ok, issues = self.check_blackwell_alignment()
        out["blackwell_aligned"] = ok
        out["blackwell_alignment_issues"] = issues
        return out


# ===========================================================================
# Scale 1: Tiny CPU CI Presets (Fast FP32 Unit/Check-Grad Presets, All 6 Variants)
# ===========================================================================


def _tiny_stage0(*, d_next: int = 32, target_ratio: float = 6.0, max_chunks: int = 12, lr_mult: float = 2.0) -> StageSpec:
    return StageSpec(
        stage_idx=0,
        d_model=16,
        d_next=d_next,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=target_ratio,
        max_chunks=max_chunks,
        lr_multiplier=lr_mult,
        ratio_loss_weight=0.03,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )


def _tiny_stage1(*, d_model: int = 24, d_next: int = 32, max_chunks: int = 6) -> StageSpec:
    return StageSpec(
        stage_idx=1,
        d_model=d_model,
        d_next=d_next,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )


def _make_tiny_ci(variant: str) -> LoopedHNetConfig:
    common: dict[str, Any] = {
        "scale": "tiny_ci",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "no_rope_layer_interval": 4,
        "qk_norm": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "tie_word_embeddings": True,
        "init_std": 0.05,
        "batch_size": 2,
        "micro_steps": 1,
        "peak_lr": 4e-3,
        "min_lr": 4e-4,
        "warmup_steps": 4,
        "total_steps": 32,
        "weight_decay": 0.01,
        "z_loss_coeff": 0.0,
        "mor_loss_weight": 0.01,
        "dtype": "float32",
    }
    if variant == "bpe_smol":
        return LoopedHNetConfig(
            name="bpe_smol_tiny_ci",
            variant="bpe_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=384,
            seq_len=16,
            max_position_embeddings=64,
            loop_depth=1,
            bpe_bytes_per_token=2.0,
            **common,
        )
    if variant == "looped_bpe_smol":
        return LoopedHNetConfig(
            name="looped_bpe_smol_tiny_ci",
            variant="looped_bpe_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=384,
            seq_len=16,
            max_position_embeddings=64,
            loop_depth=3,
            depth_mode="fixed",
            injection_mode="huginn",
            bpe_bytes_per_token=2.0,
            **common,
        )
    if variant == "hnet1_smol":
        return LoopedHNetConfig(
            name="hnet1_smol_tiny_ci",
            variant="hnet1_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=256,
            seq_len=32,
            max_position_embeddings=64,
            loop_depth=1,
            stages=(_tiny_stage0(d_next=32, target_ratio=6.0, max_chunks=12, lr_mult=2.0),),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "hnet2_smol":
        return LoopedHNetConfig(
            name="hnet2_smol_tiny_ci",
            variant="hnet2_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=256,
            seq_len=32,
            max_position_embeddings=64,
            loop_depth=1,
            stages=(
                _tiny_stage0(d_next=24, target_ratio=3.0, max_chunks=14, lr_mult=3.0),
                _tiny_stage1(d_model=24, d_next=32, max_chunks=6),
            ),
            main_lr_multiplier=0.9,
            **common,
        )
    if variant == "looped_hnet1_smol":
        return LoopedHNetConfig(
            name="looped_hnet1_smol_tiny_ci",
            variant="looped_hnet1_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=256,
            seq_len=32,
            max_position_embeddings=64,
            loop_depth=3,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=(_tiny_stage0(d_next=32, target_ratio=6.0, max_chunks=12, lr_mult=2.0),),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "looped_hnet2_smol":
        return LoopedHNetConfig(
            name="looped_hnet2_smol_tiny_ci",
            variant="looped_hnet2_smol",
            num_core_layers=4,
            intermediate_size=64,
            vocab_size=256,
            seq_len=32,
            max_position_embeddings=64,
            loop_depth=3,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=(
                _tiny_stage0(d_next=24, target_ratio=3.0, max_chunks=14, lr_mult=3.0),
                _tiny_stage1(d_model=24, d_next=32, max_chunks=6),
            ),
            main_lr_multiplier=0.9,
            **common,
        )
    raise ValueError(f"unknown variant {variant!r}")


# ===========================================================================
# Scale 2: RTX 5070 Ti 20M Family (~19.9M Iso-Param & ~45.4 MFLOP/B Iso-FLOP)
# ===========================================================================


def _rtx20m_stages_1() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=256,
            d_next=512,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=6.0,
            max_chunks=256,
            lr_multiplier=2.0,
            ratio_loss_weight=0.03,
            d_state=16,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=32,
        ),
    )


def _rtx20m_stages_2() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=256,
            d_next=256,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=3.0,
            max_chunks=512,
            lr_multiplier=3.0,
            ratio_loss_weight=0.03,
            d_state=16,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=32,
        ),
        StageSpec(
            stage_idx=1,
            d_model=256,
            d_next=512,
            num_encoder_layers=1,
            num_decoder_layers=1,
            target_ratio=3.0,
            max_chunks=192,
            lr_multiplier=1.7,
            ratio_loss_weight=0.03,
            d_state=16,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=32,
        ),
    )


def _make_rtx_20m(variant: str, *, budget: str = "iso_param") -> LoopedHNetConfig:
    if budget not in BUDGETS:
        raise ValueError(f"budget must be in {BUDGETS}, got {budget!r}")
    iso_p = budget == "iso_param"
    suffix = "" if iso_p else "_iso_flop"
    common: dict[str, Any] = {
        "scale": "rtx_20m",
        "hidden_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "no_rope_layer_interval": 4,
        "qk_norm": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "tie_word_embeddings": True,
        "batch_size": 8,
        "micro_steps": 2,
        "peak_lr": 6e-4,
        "min_lr": 0.0,
        "warmup_steps": 150,
        "total_steps": 3000,
        "wsd_decay_fraction": 0.15,
        "wsd_decay_style": "1-sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "z_loss_coeff": 1e-4,
        "mor_loss_weight": 0.01,
        "dtype": "bfloat16",
    }
    bpe_bpt = BPE_BYTES_PER_TOKEN_BY_VOCAB[4096]
    if variant == "bpe_smol":
        return LoopedHNetConfig(
            name=f"bpe_smol_rtx_20m{suffix}",
            variant="bpe_smol",
            num_core_layers=8,
            intermediate_size=1024,
            vocab_size=4096,
            seq_len=384,
            max_position_embeddings=2048,
            loop_depth=1,
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "looped_bpe_smol":
        return LoopedHNetConfig(
            name=f"looped_bpe_smol_rtx_20m{suffix}",
            variant="looped_bpe_smol",
            num_core_layers=4,
            intermediate_size=(2496 if iso_p else 1024),
            vocab_size=4096,
            seq_len=384,
            max_position_embeddings=2048,
            loop_depth=(3 if iso_p else 2),
            depth_mode="fixed",
            injection_mode="huginn",
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "hnet1_smol":
        return LoopedHNetConfig(
            name=f"hnet1_smol_rtx_20m{suffix}",
            variant="hnet1_smol",
            num_core_layers=(8 if iso_p else 12),
            intermediate_size=(896 if iso_p else 832),
            vocab_size=256,
            seq_len=1024,
            max_position_embeddings=2048,
            loop_depth=1,
            stages=_rtx20m_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "hnet2_smol":
        return LoopedHNetConfig(
            name=f"hnet2_smol_rtx_20m{suffix}",
            variant="hnet2_smol",
            num_core_layers=(8 if iso_p else 16),
            intermediate_size=832,
            vocab_size=256,
            seq_len=1024,
            max_position_embeddings=2048,
            loop_depth=1,
            stages=_rtx20m_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    if variant == "looped_hnet1_smol":
        return LoopedHNetConfig(
            name=f"looped_hnet1_smol_rtx_20m{suffix}",
            variant="looped_hnet1_smol",
            num_core_layers=4,
            intermediate_size=(2240 if iso_p else 832),
            vocab_size=256,
            seq_len=1024,
            max_position_embeddings=2048,
            loop_depth=3,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_rtx20m_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "looped_hnet2_smol":
        return LoopedHNetConfig(
            name=f"looped_hnet2_smol_rtx_20m{suffix}",
            variant="looped_hnet2_smol",
            num_core_layers=4,
            intermediate_size=(2048 if iso_p else 832),
            vocab_size=256,
            seq_len=1024,
            max_position_embeddings=2048,
            loop_depth=4,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_rtx20m_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    raise ValueError(f"unknown variant {variant!r}")


# ===========================================================================
# Scale 3: B200 60M Family (~55.9M Iso-Param & ~112.8 MFLOP/B Iso-FLOP)
# ===========================================================================


def _b200_60m_stages_1() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=256,
            d_next=768,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=6.0,
            max_chunks=512,
            lr_multiplier=2.0,
            ratio_loss_weight=0.03,
            d_state=32,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
    )


def _b200_60m_stages_2() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=256,
            d_next=512,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=3.0,
            max_chunks=1024,
            lr_multiplier=3.0,
            ratio_loss_weight=0.03,
            d_state=32,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
        StageSpec(
            stage_idx=1,
            d_model=512,
            d_next=768,
            num_encoder_layers=1,
            num_decoder_layers=1,
            target_ratio=3.0,
            max_chunks=384,
            lr_multiplier=1.7,
            ratio_loss_weight=0.03,
            d_state=32,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
    )


def _make_b200_60m(variant: str, *, budget: str = "iso_param") -> LoopedHNetConfig:
    if budget not in BUDGETS:
        raise ValueError(f"budget must be in {BUDGETS}, got {budget!r}")
    iso_p = budget == "iso_param"
    suffix = "" if iso_p else "_iso_flop"
    common: dict[str, Any] = {
        "scale": "b200_60m",
        "hidden_size": 768,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "no_rope_layer_interval": 4,
        "qk_norm": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "tie_word_embeddings": True,
        "batch_size": 16,
        "micro_steps": 2,
        "peak_lr": 5e-4,
        "min_lr": 0.0,
        "warmup_steps": 250,
        "total_steps": 6000,
        "wsd_decay_fraction": 0.15,
        "wsd_decay_style": "1-sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "z_loss_coeff": 1e-4,
        "mor_loss_weight": 0.01,
        "dtype": "bfloat16",
    }
    bpe_bpt = BPE_BYTES_PER_TOKEN_BY_VOCAB[8192]
    if variant == "bpe_smol":
        return LoopedHNetConfig(
            name=f"bpe_smol_b200_60m{suffix}",
            variant="bpe_smol",
            num_core_layers=8,
            intermediate_size=2048,
            vocab_size=8192,
            seq_len=640,
            max_position_embeddings=4096,
            loop_depth=1,
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "looped_bpe_smol":
        return LoopedHNetConfig(
            name=f"looped_bpe_smol_b200_60m{suffix}",
            variant="looped_bpe_smol",
            num_core_layers=4,
            intermediate_size=(4736 if iso_p else 2048),
            vocab_size=8192,
            seq_len=640,
            max_position_embeddings=4096,
            loop_depth=(3 if iso_p else 2),
            depth_mode="fixed",
            injection_mode="huginn",
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "hnet1_smol":
        return LoopedHNetConfig(
            name=f"hnet1_smol_b200_60m{suffix}",
            variant="hnet1_smol",
            num_core_layers=(8 if iso_p else 12),
            intermediate_size=(2176 if iso_p else 2432),
            vocab_size=256,
            seq_len=2048,
            max_position_embeddings=4096,
            loop_depth=1,
            stages=_b200_60m_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "hnet2_smol":
        return LoopedHNetConfig(
            name=f"hnet2_smol_b200_60m{suffix}",
            variant="hnet2_smol",
            num_core_layers=(8 if iso_p else 16),
            intermediate_size=(1984 if iso_p else 2496),
            vocab_size=256,
            seq_len=2048,
            max_position_embeddings=4096,
            loop_depth=1,
            stages=_b200_60m_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    if variant == "looped_hnet1_smol":
        return LoopedHNetConfig(
            name=f"looped_hnet1_smol_b200_60m{suffix}",
            variant="looped_hnet1_smol",
            num_core_layers=4,
            intermediate_size=(5056 if iso_p else 2432),
            vocab_size=256,
            seq_len=2048,
            max_position_embeddings=4096,
            loop_depth=3,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_b200_60m_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "looped_hnet2_smol":
        return LoopedHNetConfig(
            name=f"looped_hnet2_smol_b200_60m{suffix}",
            variant="looped_hnet2_smol",
            num_core_layers=4,
            intermediate_size=(4608 if iso_p else 2496),
            vocab_size=256,
            seq_len=2048,
            max_position_embeddings=4096,
            loop_depth=4,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_b200_60m_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    raise ValueError(f"unknown variant {variant!r}")


# ===========================================================================
# Scale 4: SmolLM3-3B Equivalent Plan (D=2048, 36L-Equiv, $0.00 CPU VRAM Planner)
# ===========================================================================


def _smol3b_stages_1() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=1024,
            d_next=2048,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=6.0,
            max_chunks=3072,
            lr_multiplier=2.0,
            ratio_loss_weight=0.03,
            d_state=64,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
    )


def _smol3b_stages_2() -> tuple[StageSpec, ...]:
    return (
        StageSpec(
            stage_idx=0,
            d_model=1024,
            d_next=1536,
            num_encoder_layers=4,
            num_decoder_layers=4,
            target_ratio=3.0,
            max_chunks=6144,
            lr_multiplier=3.0,
            ratio_loss_weight=0.03,
            d_state=64,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
        StageSpec(
            stage_idx=1,
            d_model=1536,
            d_next=2048,
            num_encoder_layers=1,
            num_decoder_layers=1,
            target_ratio=3.0,
            max_chunks=2048,
            lr_multiplier=1.7,
            ratio_loss_weight=0.03,
            d_state=64,
            d_conv=4,
            expand=2,
            headdim=64,
            ngroups=1,
            chunk_size=64,
        ),
    )


def _make_smollm3_3b_plan(variant: str) -> LoopedHNetConfig:
    common: dict[str, Any] = {
        "scale": "smollm3_3b_plan",
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 11008,
        "no_rope_layer_interval": 4,
        "qk_norm": False,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "tie_word_embeddings": True,
        "checkpoint_core": True,
        "batch_size": 1,
        "micro_steps": 1,
        "peak_lr": 2e-4,
        "min_lr": 0.0,
        "warmup_steps": 2000,
        "total_steps": 100_000,
        "wsd_decay_fraction": 0.10,
        "wsd_decay_style": "1-sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "z_loss_coeff": 0.0,
        "mor_loss_weight": 0.01,
        "dtype": "bfloat16",
    }
    bpe_bpt = BPE_BYTES_PER_TOKEN_BY_VOCAB[128256]
    if variant == "bpe_smol":
        return LoopedHNetConfig(
            name="bpe_smol_3b_plan",
            variant="bpe_smol",
            num_core_layers=36,
            vocab_size=128256,
            seq_len=4096,
            max_position_embeddings=65536,
            loop_depth=1,
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "looped_bpe_smol":
        return LoopedHNetConfig(
            name="looped_bpe_smol_3b_plan",
            variant="looped_bpe_smol",
            num_prelude_layers=4,
            num_core_layers=4,
            num_coda_layers=4,
            vocab_size=128256,
            seq_len=4096,
            max_position_embeddings=65536,
            loop_depth=7,
            depth_mode="fixed",
            injection_mode="huginn",
            bpe_bytes_per_token=bpe_bpt,
            **common,
        )
    if variant == "hnet1_smol":
        return LoopedHNetConfig(
            name="hnet1_smol_3b_plan",
            variant="hnet1_smol",
            num_core_layers=36,
            vocab_size=256,
            seq_len=16384,
            max_position_embeddings=65536,
            loop_depth=1,
            stages=_smol3b_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "hnet2_smol":
        return LoopedHNetConfig(
            name="hnet2_smol_3b_plan",
            variant="hnet2_smol",
            num_core_layers=36,
            vocab_size=256,
            seq_len=16384,
            max_position_embeddings=65536,
            loop_depth=1,
            stages=_smol3b_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    if variant == "looped_hnet1_smol":
        return LoopedHNetConfig(
            name="looped_hnet1_smol_3b_plan",
            variant="looped_hnet1_smol",
            num_core_layers=4,
            vocab_size=256,
            seq_len=16384,
            max_position_embeddings=65536,
            loop_depth=9,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_smol3b_stages_1(),
            main_lr_multiplier=1.0,
            **common,
        )
    if variant == "looped_hnet2_smol":
        return LoopedHNetConfig(
            name="looped_hnet2_smol_3b_plan",
            variant="looped_hnet2_smol",
            num_core_layers=4,
            vocab_size=256,
            seq_len=16384,
            max_position_embeddings=65536,
            loop_depth=9,
            depth_mode="fixed",
            injection_mode="huginn",
            stages=_smol3b_stages_2(),
            main_lr_multiplier=0.9,
            **common,
        )
    raise ValueError(f"unknown variant {variant!r}")


# ===========================================================================
# Preset Registry & Comparison Table Builders
# ===========================================================================


def _build_presets() -> dict[str, LoopedHNetConfig]:
    reg: dict[str, LoopedHNetConfig] = {}
    for v in VARIANTS:
        c_tiny = _make_tiny_ci(v)
        reg[c_tiny.name] = c_tiny
        for b in BUDGETS:
            c_rtx = _make_rtx_20m(v, budget=b)
            reg[c_rtx.name] = c_rtx
            c_b200 = _make_b200_60m(v, budget=b)
            reg[c_b200.name] = c_b200
        c_3b = _make_smollm3_3b_plan(v)
        reg[c_3b.name] = c_3b
    return reg


PRESETS: dict[str, LoopedHNetConfig] = _build_presets()


def get_preset(
    variant: str,
    scale: str = "rtx_20m",
    *,
    budget: str = "iso_param",
    **overrides: Any,
) -> LoopedHNetConfig:
    """Fetch any preset by ``(variant, scale, budget)`` with optional 1-variable overrides."""
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if scale not in SCALES:
        raise KeyError(f"unknown scale {scale!r}; expected one of {SCALES}")
    if scale == "tiny_ci":
        cfg = _make_tiny_ci(variant)
    elif scale == "rtx_20m":
        cfg = _make_rtx_20m(variant, budget=budget)
    elif scale == "b200_60m":
        cfg = _make_b200_60m(variant, budget=budget)
    else:
        cfg = _make_smollm3_3b_plan(variant)
    return cfg.with_overrides(**overrides) if overrides else cfg


def get_scale_presets(scale: str, *, budget: str = "iso_param") -> dict[str, LoopedHNetConfig]:
    """Return all 6 controlled variants for a given scale and budget (``iso_param`` or ``iso_flop``)."""
    return {v: get_preset(v, scale, budget=budget) for v in VARIANTS}


def build_iso_budget_table(scale: str, *, budget: str = "iso_param") -> list[dict[str, Any]]:
    """Compute exact Iso-Param / Iso-FLOP comparison table relative to ``bpe_smol``."""
    cfgs = get_scale_presets(scale, budget=budget)
    base = cfgs["bpe_smol"]
    base_params = float(base.parameter_count())
    base_flops = float(base.flops_per_byte()["total"])
    base_actual_flops = float(base.actual_gpu_flops_per_byte()["total"])
    rows: list[dict[str, Any]] = []
    for variant, cfg in cfgs.items():
        pb = cfg.param_count_breakdown()
        fb = cfg.flops_per_byte()
        afb = cfg.actual_gpu_flops_per_byte()
        ok_align, issues = cfg.check_blackwell_alignment()
        rows.append(
            {
                "name": cfg.name,
                "variant": variant,
                "scale": scale,
                "budget": budget,
                "unique_params": pb["total"],
                "unique_params_m": round(pb["total"] / 1e6, 3),
                "param_delta_pct": round(100.0 * (float(pb["total"]) - base_params) / base_params, 2),
                "embedding_params": pb["embedding"],
                "stage_params": pb["byte_stages"],
                "core_params": pb["core"] + pb["prelude"] + pb["coda"] + pb["exit_gate"],
                "loop_depth": cfg.loop_depth,
                "effective_transformer_depth": cfg.effective_transformer_depth,
                "seq_len": cfg.seq_len,
                "main_seq_len": cfg.main_seq_len,
                "mflops_per_byte": round(fb["mflops_per_byte"], 3),
                "flops_delta_pct": round(100.0 * (fb["total"] - base_flops) / base_flops, 2),
                "actual_mflops_per_byte": round(afb["mflops_per_byte"], 3),
                "actual_flops_delta_pct": round(100.0 * (afb["total"] - base_actual_flops) / base_actual_flops, 2),
                "padding_overhead_ratio": round(afb["padding_overhead_ratio"], 3),
                "blackwell_aligned": ok_align,
                "alignment_issues": issues,
            }
        )
    return rows
