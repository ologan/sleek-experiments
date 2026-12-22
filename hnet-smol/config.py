# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration and controlled presets for Zero-PyTorch Blackwell **H-Net Smol** (Track 4).

Directly inspired by Cartesia's *From Tokens to Bytes* Parts 1 & 2 and HuggingFaceTB's
*Smol Training Playbook*, wrapping SmolLM3's ``3:1 RoPE:NoPE`` GQA Transformer inside 1-stage
(``m4 - Smol(3:1 RoPE:NoPE) - m4``, ``N=6``) and 2-stage (``m4 - [m1 - Smol(3:1 RoPE:NoPE) - m1] - m4``,
``N=[3, 3] -> 9x``) byte-level Dynamic Chunking hierarchies.

Provides all **4 controlled baselines** across **5 scales** (``tiny_ci``, ``gpu_smoke``,
``proxy_135m``, ``proxy_360m``, ``smollm3_3b``):
  1. ``bpe_smol``   — Standard BPE-tokenized SmolLM3 Playbook baseline (``vocab=128,256`` at 3B:
                      ``262.7M`` embedding parameters!)
  2. ``byte_smol``  — Isotropic byte-level SmolLM3 (``vocab=256``, zero Dynamic Chunking;
                      exposes raw byte sequence quadratic attention bottleneck)
  3. ``hnet1_smol`` — 1-Stage H-Net Smol (``m4`` Mamba-2 byte enc/dec + DC ``N=6`` +
                      SmolLM3 ``3:1 RoPE:NoPE`` Main Network, LR multipliers ``[2.0, 1.0]``)
  4. ``hnet2_smol`` — 2-Stage H-Net Smol (``m4 - [m1 - Smol(3:1 RoPE:NoPE) - m1] - m4``,
                      DC ``N=[3, 3] -> 9x`` byte compression, LR multipliers ``[3.0, 1.7, 0.9]``)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

__all__ = [
    "PRESETS",
    "SCALES",
    "VARIANTS",
    "HNetSmolConfig",
    "Mamba2StageSpec",
    "bpe_smol_3b",
    "bpe_smol_gpu_smoke",
    "bpe_smol_proxy_135m",
    "bpe_smol_proxy_360m",
    "bpe_smol_tiny_ci",
    "byte_smol_3b",
    "byte_smol_gpu_smoke",
    "byte_smol_proxy_135m",
    "byte_smol_proxy_360m",
    "byte_smol_tiny_ci",
    "get_preset",
    "get_scale_presets",
    "hnet1_smol_3b",
    "hnet1_smol_gpu_smoke",
    "hnet1_smol_proxy_135m",
    "hnet1_smol_proxy_360m",
    "hnet1_smol_tiny_ci",
    "hnet2_smol_3b",
    "hnet2_smol_gpu_smoke",
    "hnet2_smol_proxy_135m",
    "hnet2_smol_proxy_360m",
    "hnet2_smol_tiny_ci",
]

VARIANTS: tuple[str, ...] = ("bpe_smol", "byte_smol", "hnet1_smol", "hnet2_smol")
SCALES: tuple[str, ...] = ("tiny_ci", "gpu_smoke", "proxy_135m", "proxy_360m", "smollm3_3b")

_VALID_DTYPES: tuple[str, ...] = ("float32", "bfloat16")
_VALID_OPT_MODES: tuple[str, ...] = ("adamw", "adamw_sr")
_VALID_LR_SCHEDULES: tuple[str, ...] = ("wsd", "cosine")
_VALID_WSD_DECAYS: tuple[str, ...] = ("1-sqrt", "cosine", "linear")
_VALID_STE_MODES: tuple[str, ...] = ("straight_through", "exact_c", "no_ste")
_VALID_RESIDUAL_INITS: tuple[str, ...] = ("small", "identity", "zero")


@dataclass(frozen=True)
class Mamba2StageSpec:
    """Self-contained configuration for one H-Net Mamba-2 + Dynamic Chunking stage."""

    stage_idx: int
    d_model: int
    d_next: int
    num_encoder_layers: int
    num_decoder_layers: int
    target_ratio: float
    max_chunks: int
    lr_multiplier: float
    ratio_loss_weight: float = 0.03
    d_state: int = 64
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    chunk_size: int = 64
    residual_proj_init: str = "small"
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.stage_idx < 0:
            raise ValueError(f"stage_idx must be >= 0, got {self.stage_idx}")
        if self.d_model <= 0 or self.d_next < self.d_model:
            raise ValueError(f"requires 0 < d_model ({self.d_model}) <= d_next ({self.d_next})")
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ValueError(
                f"requires >= 1 encoder and decoder layer, got enc={self.num_encoder_layers}, dec={self.num_decoder_layers}"
            )
        if self.target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be > 1.0, got {self.target_ratio}")
        if self.max_chunks < 1:
            raise ValueError(f"max_chunks must be >= 1, got {self.max_chunks}")
        if self.lr_multiplier <= 0.0:
            raise ValueError(f"lr_multiplier must be > 0, got {self.lr_multiplier}")
        if self.ratio_loss_weight < 0.0:
            raise ValueError(f"ratio_loss_weight must be >= 0, got {self.ratio_loss_weight}")
        if self.expand <= 0 or self.headdim <= 0 or (self.d_inner % self.headdim) != 0:
            raise ValueError(f"d_inner={self.d_inner} must be divisible by headdim={self.headdim}")
        if self.ngroups <= 0 or (self.nheads % self.ngroups) != 0:
            raise ValueError(f"nheads={self.nheads} must be divisible by ngroups={self.ngroups}")
        if self.d_state <= 0 or self.d_conv not in (2, 3, 4) or self.chunk_size <= 0:
            raise ValueError(
                f"invalid Mamba-2 dims: d_state={self.d_state}, d_conv={self.d_conv}, chunk_size={self.chunk_size}"
            )
        if self.residual_proj_init not in _VALID_RESIDUAL_INITS:
            raise ValueError(f"residual_proj_init must be in {_VALID_RESIDUAL_INITS}, got {self.residual_proj_init!r}")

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
    def d_in_proj(self) -> int:
        return self.d_inner + self.d_conv_ch + self.nheads

    def mamba2_parameter_count(self) -> int:
        """Exact trainable parameter count of one Mamba-2 SSD block in this stage."""
        d = int(self.d_model)
        d_in = self.d_in_proj
        d_c = self.d_conv_ch
        h = self.nheads
        return (
            d  # norm_w
            + d_in * d  # in_proj
            + d_c * int(self.d_conv)  # conv_w
            + d_c  # conv_b
            + h  # A_log
            + h  # D
            + h  # dt_bias
            + d * self.d_inner  # out_proj
        )

    def stage_parameter_count(self) -> int:
        """Exact trainable parameter count of this entire stage (Enc + Router + DeChunk + Dec)."""
        d = int(self.d_model)
        m2 = self.mamba2_parameter_count()
        enc_dec = (int(self.num_encoder_layers) + int(self.num_decoder_layers)) * m2
        router = 2 * d * d  # W_q, W_k
        dechunk = d * d + d  # residual_proj + dechunk_norm_w
        return enc_dec + router + dechunk


@dataclass(frozen=True)
class HNetSmolConfig:
    """Unified configuration for all 4 controlled H-Net Smol baselines & Round 104 Looped hook."""

    name: str
    variant: str  # "bpe_smol" | "byte_smol" | "hnet1_smol" | "hnet2_smol"
    scale: str  # "tiny_ci" | "gpu_smoke" | "proxy_135m" | "proxy_360m" | "smollm3_3b"

    # Coarse SmolLM3 Main Network geometry (3:1 RoPE:NoPE, GQA, SwiGLU, Pre-RMSNorm)
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    seq_len: int
    max_position_embeddings: int = 4096
    no_rope_layer_interval: int = 4
    tie_word_embeddings: bool = True
    use_doc_masking: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 50_000.0
    qk_norm: bool = False
    z_loss_coeff: float = 0.0
    no_weight_decay_on_embeddings: bool = True
    init_std: float = 0.02
    eos_token_id: int = 2

    # H-Net Dynamic Chunking stages (0 for bpe_smol/byte_smol, 1 for hnet1_smol, 2 for hnet2_smol)
    stages: tuple[Mamba2StageSpec, ...] = ()
    main_lr_multiplier: float = 1.0
    ste_mode: str = "straight_through"
    checkpoint_main_layers: bool = False
    add_main_final_norm: bool = True

    # Optional Round 104 Looped-Core hook (loop_depth == 1 -> standard DenseSmolCore)
    loop_depth: int = 1
    loop_bptt_steps: int | None = None
    use_input_injection: bool = False
    use_ouro_exit_gate: bool = False

    # Smol Playbook optimizer & WSD recipe
    lr_schedule: str = "wsd"
    wsd_decay_style: str = "1-sqrt"
    wsd_decay_fraction: float = 0.10
    peak_lr: float = 2e-4
    min_lr: float = 0.0
    warmup_steps: int = 2000
    total_steps: int = 20_000
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    optimizer_mode: str = "adamw"
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("HNetSmolConfig.name must be non-empty")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be in {VARIANTS}, got {self.variant!r}")
        if self.hidden_size <= 0 or self.num_hidden_layers <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size, num_hidden_layers, and intermediate_size must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if (self.hidden_size % self.num_attention_heads) != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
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
        if self.max_position_embeddings < self.main_seq_len:
            raise ValueError(
                f"max_position_embeddings ({self.max_position_embeddings}) must be >= main_seq_len ({self.main_seq_len})"
            )
        if self.no_rope_layer_interval < 0:
            raise ValueError(f"no_rope_layer_interval must be >= 0, got {self.no_rope_layer_interval}")
        if self.rms_norm_eps <= 0.0 or self.rope_theta <= 0.0 or self.init_std <= 0.0:
            raise ValueError("rms_norm_eps, rope_theta, and init_std must be positive")
        if self.z_loss_coeff < 0.0:
            raise ValueError(f"z_loss_coeff must be >= 0, got {self.z_loss_coeff}")
        if not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(f"eos_token_id ({self.eos_token_id}) must be in [0, vocab_size={self.vocab_size})")
        if self.main_lr_multiplier <= 0.0:
            raise ValueError(f"main_lr_multiplier must be > 0, got {self.main_lr_multiplier}")
        if self.ste_mode not in _VALID_STE_MODES:
            raise ValueError(f"ste_mode must be in {_VALID_STE_MODES}, got {self.ste_mode!r}")
        if self.loop_depth < 1:
            raise ValueError(f"loop_depth must be >= 1, got {self.loop_depth}")
        if self.loop_bptt_steps is not None and not (1 <= self.loop_bptt_steps <= self.loop_depth):
            raise ValueError(f"loop_bptt_steps ({self.loop_bptt_steps}) must be in [1, loop_depth={self.loop_depth}]")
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
        if self.peak_lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.peak_lr:
            raise ValueError(f"invalid LR bounds: peak_lr={self.peak_lr}, min_lr={self.min_lr}")
        if self.warmup_steps < 0 or self.total_steps < 1:
            raise ValueError(f"invalid step counts: warmup={self.warmup_steps}, total={self.total_steps}")

        expected_stages = {"bpe_smol": 0, "byte_smol": 0, "hnet1_smol": 1, "hnet2_smol": 2}[self.variant]
        if len(self.stages) != expected_stages:
            raise ValueError(
                f"variant {self.variant!r} expects {expected_stages} stages, got {len(self.stages)}"
            )
        if self.variant in ("byte_smol", "hnet1_smol", "hnet2_smol") and self.vocab_size != 256:
            raise ValueError(f"byte-level variant {self.variant!r} requires vocab_size=256, got {self.vocab_size}")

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
        return self.variant != "bpe_smol"

    @property
    def main_seq_len(self) -> int:
        """Sequence length seen by the coarse SmolLM3 Main Network."""
        return int(self.stages[-1].max_chunks) if self.stages else int(self.seq_len)

    @property
    def effective_depth(self) -> int:
        return int(self.num_hidden_layers) * int(self.loop_depth)

    @property
    def target_ratios(self) -> tuple[float, ...]:
        return tuple(float(st.target_ratio) for st in self.stages)

    @property
    def total_target_compression(self) -> float:
        prod = 1.0
        for st in self.stages:
            prod *= float(st.target_ratio)
        return prod

    @property
    def lr_multipliers(self) -> tuple[float, ...]:
        if not self.stages:
            return (float(self.main_lr_multiplier),)
        return (*tuple(float(st.lr_multiplier) for st in self.stages), float(self.main_lr_multiplier))

    @property
    def d_hierarchy(self) -> tuple[int, ...]:
        if not self.stages:
            return (int(self.hidden_size),)
        return (*tuple(int(st.d_model) for st in self.stages), int(self.hidden_size))

    @property
    def arch_layout(self) -> str:
        core_tag = (
            f"Smol({self.num_hidden_layers}L x r{self.loop_depth}, 3:1 RoPE:NoPE)"
            if self.loop_depth > 1
            else f"Smol({self.num_hidden_layers}L, 3:1 RoPE:NoPE)"
        )
        if not self.stages:
            prefix = "BPE" if self.variant == "bpe_smol" else "Byte"
            return f"{prefix} - {core_tag}"
        inner = core_tag
        for st in reversed(self.stages):
            seg = f"m{st.num_encoder_layers} - {inner} - m{st.num_decoder_layers}"
            inner = f"[{seg}]" if st.stage_idx > 0 else seg
        return inner

    def layer_uses_rope(self, layer_idx: int) -> bool:
        """Exact SmolLM3 ``3:1 RoPE:NoPE`` schedule (every 4th layer omits RoPE)."""
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        if self.no_rope_layer_interval == 0:
            return True
        return ((layer_idx + 1) % self.no_rope_layer_interval) != 0

    def rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.layer_uses_rope(i) for i in range(self.num_hidden_layers))

    def per_main_layer_parameter_count(self) -> int:
        """Exact parameter count of one SmolLM3 GQA SwiGLU transformer block."""
        d = int(self.hidden_size)
        hq_d = int(self.num_attention_heads) * self.head_dim
        hkv_d = int(self.num_key_value_heads) * self.head_dim
        inter = int(self.intermediate_size)
        attn = (hq_d * d) + (hkv_d * d) + (hkv_d * d) + (d * hq_d)
        qk = (2 * self.head_dim) if self.qk_norm else 0
        mlp = 3 * inter * d
        norms = 2 * d
        return attn + qk + mlp + norms

    def embedding_parameter_count(self) -> int:
        """Exact embedding (+ untied LM head) parameter count."""
        d_in = int(self.stages[0].d_model) if self.stages else int(self.hidden_size)
        mult = 1 if self.tie_word_embeddings else 2
        return mult * int(self.vocab_size) * d_in

    def stages_parameter_count(self) -> int:
        """Exact parameter count across all Mamba-2 + Dynamic Chunking stages."""
        return sum(st.stage_parameter_count() for st in self.stages)

    def main_network_parameter_count(self) -> int:
        """Exact parameter count of the coarse SmolLM3 Main Network (including adapt/exit/final norm)."""
        d = int(self.hidden_size)
        blocks = int(self.num_hidden_layers) * self.per_main_layer_parameter_count()
        adapt = d if self.use_input_injection else 0
        ouro = (d + 1) if self.use_ouro_exit_gate else 0
        main_norm = d if (self.is_hierarchical and self.add_main_final_norm) else 0
        return blocks + adapt + ouro + main_norm

    def parameter_count(self) -> int:
        """Exact total trainable parameter count (matches ``sum(prod(shape))`` of ``param_specs()``)."""
        d_out = int(self.stages[0].d_model) if self.stages else int(self.hidden_size)
        final_norm = d_out
        return (
            self.embedding_parameter_count()
            + self.stages_parameter_count()
            + self.main_network_parameter_count()
            + final_norm
        )

    def embedding_reallocation_report(self, bpe_baseline: HNetSmolConfig) -> dict[str, Any]:
        """Quantify BPE embedding parameter savings reallocated into H-Net byte stages."""
        bpe_emb = bpe_baseline.embedding_parameter_count()
        my_emb = self.embedding_parameter_count()
        freed_emb = bpe_emb - my_emb
        stage_p = self.stages_parameter_count()
        net_delta_vs_bpe = self.parameter_count() - bpe_baseline.parameter_count()
        per_layer = bpe_baseline.per_main_layer_parameter_count()
        return {
            "variant": self.variant,
            "scale": self.scale,
            "bpe_embedding_params": bpe_emb,
            "variant_embedding_params": my_emb,
            "freed_embedding_params": freed_emb,
            "freed_embedding_pct_of_bpe_total": round(100.0 * freed_emb / max(1, bpe_baseline.parameter_count()), 2),
            "hnet_stage_params": stage_p,
            "remaining_freed_budget_after_stages": freed_emb - stage_p,
            "equivalent_extra_smol_layers_freed": round((freed_emb - stage_p) / max(1, per_layer), 2),
            "total_params": self.parameter_count(),
            "bpe_total_params": bpe_baseline.parameter_count(),
            "net_param_delta_vs_bpe": net_delta_vs_bpe,
        }

    def with_overrides(self, **kwargs: Any) -> HNetSmolConfig:
        """Return a copy with controlled overrides (Playbook 1-variable-at-a-time discipline)."""
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        sched = self.rope_schedule()
        out["head_dim"] = self.head_dim
        out["gqa_ratio"] = self.gqa_ratio
        out["num_stages"] = self.num_stages
        out["main_seq_len"] = self.main_seq_len
        out["arch_layout"] = self.arch_layout
        out["target_ratios"] = list(self.target_ratios)
        out["total_target_compression"] = self.total_target_compression
        out["lr_multipliers"] = list(self.lr_multipliers)
        out["embedding_params"] = self.embedding_parameter_count()
        out["stages_params"] = self.stages_parameter_count()
        out["main_network_params"] = self.main_network_parameter_count()
        out["parameter_count"] = self.parameter_count()
        out["num_rope_layers"] = sum(sched)
        out["num_nope_layers"] = len(sched) - sum(sched)
        return out


# ===========================================================================
# Scale 1: Tiny CPU CI (Strictly Parameter-Budget-Matched ~54K Params, 4L 3:1 RoPE:NoPE, 4:1 GQA)
# ===========================================================================


def bpe_smol_tiny_ci(*, seq_len: int = 16, vocab_size: int = 384, dtype: str = "float32") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="bpe_smol_tiny_ci",
        variant="bpe_smol",
        scale="tiny_ci",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=80,
        vocab_size=vocab_size,
        seq_len=seq_len,
        max_position_embeddings=max(64, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        peak_lr=4e-3,
        min_lr=4e-4,
        warmup_steps=4,
        total_steps=30,
        weight_decay=0.01,
        dtype=dtype,
    )


def byte_smol_tiny_ci(*, seq_len: int = 32, dtype: str = "float32") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="byte_smol_tiny_ci",
        variant="byte_smol",
        scale="tiny_ci",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=92,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(64, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        peak_lr=4e-3,
        min_lr=4e-4,
        warmup_steps=4,
        total_steps=30,
        weight_decay=0.01,
        dtype=dtype,
    )


def hnet1_smol_tiny_ci(
    *,
    seq_len: int = 32,
    max_chunks: int = 16,
    enc_layers: int = 2,
    dec_layers: int = 2,
    dtype: str = "float32",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=16,
        d_next=32,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
    )
    return HNetSmolConfig(
        name="hnet1_smol_tiny_ci",
        variant="hnet1_smol",
        scale="tiny_ci",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=68,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(64, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        stages=(st0,),
        main_lr_multiplier=1.0,
        peak_lr=4e-3,
        min_lr=4e-4,
        warmup_steps=4,
        total_steps=30,
        weight_decay=0.01,
        dtype=dtype,
    )


def hnet2_smol_tiny_ci(
    *,
    seq_len: int = 32,
    max_chunks_0: int = 16,
    max_chunks_1: int = 8,
    enc_layers_0: int = 2,
    dec_layers_0: int = 2,
    dtype: str = "float32",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=16,
        d_next=24,
        num_encoder_layers=enc_layers_0,
        num_decoder_layers=dec_layers_0,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=24,
        d_next=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
    )
    return HNetSmolConfig(
        name="hnet2_smol_tiny_ci",
        variant="hnet2_smol",
        scale="tiny_ci",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=44,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(64, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        peak_lr=4e-3,
        min_lr=4e-4,
        warmup_steps=4,
        total_steps=30,
        weight_decay=0.01,
        dtype=dtype,
    )


# ===========================================================================
# Scale 2: Blackwell GPU Smoke (Parameter-Matched ~4.25M Params, m4 Mamba-2 nheads=8 TMA-aligned)
# ===========================================================================


def bpe_smol_gpu_smoke(*, seq_len: int = 128, vocab_size: int = 1024, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="bpe_smol_gpu_smoke",
        variant="bpe_smol",
        scale="gpu_smoke",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=1088,
        vocab_size=vocab_size,
        seq_len=seq_len,
        max_position_embeddings=max(512, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=40,
        weight_decay=0.1,
        dtype=dtype,
    )


def byte_smol_gpu_smoke(*, seq_len: int = 256, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="byte_smol_gpu_smoke",
        variant="byte_smol",
        scale="gpu_smoke",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=1152,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(512, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=40,
        weight_decay=0.1,
        dtype=dtype,
    )


def hnet1_smol_gpu_smoke(
    *,
    seq_len: int = 256,
    max_chunks: int = 64,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    """1-Stage H-Net Smol GPU smoke: ``m4 - Smol(4L, 3:1 RoPE:NoPE, 4:1 GQA) - m4``, ``N=6``, ``nheads=8``."""
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    return HNetSmolConfig(
        name="hnet1_smol_gpu_smoke",
        variant="hnet1_smol",
        scale="gpu_smoke",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=864,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(512, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        stages=(st0,),
        main_lr_multiplier=1.0,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=40,
        weight_decay=0.1,
        dtype=dtype,
    )


def hnet2_smol_gpu_smoke(
    *,
    seq_len: int = 256,
    max_chunks_0: int = 128,
    max_chunks_1: int = 64,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    """2-Stage H-Net Smol GPU smoke: ``m4 - [m1 - Smol(4L, 3:1 RoPE:NoPE) - m1] - m4``, ``N=[3, 3]``, ``nheads=8``."""
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=128,
        d_next=128,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=128,
        d_next=256,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    return HNetSmolConfig(
        name="hnet2_smol_gpu_smoke",
        variant="hnet2_smol",
        scale="gpu_smoke",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=768,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(512, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=40,
        weight_decay=0.1,
        dtype=dtype,
    )


# ===========================================================================
# Scale 3: Proxy-135M (SmolLM2-135M Geometry, 32L = 8x [R,R,R,N], 3:1 GQA, V_bpe=49,152 -> 28.3M Embed)
# ===========================================================================


def bpe_smol_proxy_135m(*, seq_len: int = 2048, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="bpe_smol_proxy_135m",
        variant="bpe_smol",
        scale="proxy_135m",
        hidden_size=576,
        num_hidden_layers=32,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=49152,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        peak_lr=6e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def byte_smol_proxy_135m(*, seq_len: int = 2048, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="byte_smol_proxy_135m",
        variant="byte_smol",
        scale="proxy_135m",
        hidden_size=576,
        num_hidden_layers=32,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        peak_lr=6e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def hnet1_smol_proxy_135m(
    *,
    seq_len: int = 2048,
    max_chunks: int = 512,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=384,
        d_next=576,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet1_smol_proxy_135m",
        variant="hnet1_smol",
        scale="proxy_135m",
        hidden_size=576,
        num_hidden_layers=32,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        stages=(st0,),
        main_lr_multiplier=1.0,
        checkpoint_main_layers=True,
        peak_lr=6e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def hnet2_smol_proxy_135m(
    *,
    seq_len: int = 2048,
    max_chunks_0: int = 896,
    max_chunks_1: int = 384,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=384,
        d_next=512,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=512,
        d_next=576,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet2_smol_proxy_135m",
        variant="hnet2_smol",
        scale="proxy_135m",
        hidden_size=576,
        num_hidden_layers=32,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        checkpoint_main_layers=True,
        peak_lr=6e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


# ===========================================================================
# Scale 4: Proxy-360M (SmolLM2-360M Geometry, 32L = 8x [R,R,R,N], 3:1 GQA, V_bpe=49,152 -> 47.2M Embed)
# ===========================================================================


def bpe_smol_proxy_360m(*, seq_len: int = 2048, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="bpe_smol_proxy_360m",
        variant="bpe_smol",
        scale="proxy_360m",
        hidden_size=960,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        intermediate_size=2560,
        vocab_size=49152,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        peak_lr=5e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def byte_smol_proxy_360m(*, seq_len: int = 2048, dtype: str = "bfloat16") -> HNetSmolConfig:
    return HNetSmolConfig(
        name="byte_smol_proxy_360m",
        variant="byte_smol",
        scale="proxy_360m",
        hidden_size=960,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        intermediate_size=2560,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        peak_lr=5e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def hnet1_smol_proxy_360m(
    *,
    seq_len: int = 2048,
    max_chunks: int = 512,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=512,
        d_next=960,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet1_smol_proxy_360m",
        variant="hnet1_smol",
        scale="proxy_360m",
        hidden_size=960,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        intermediate_size=2560,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        stages=(st0,),
        main_lr_multiplier=1.0,
        checkpoint_main_layers=True,
        peak_lr=5e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


def hnet2_smol_proxy_360m(
    *,
    seq_len: int = 2048,
    max_chunks_0: int = 896,
    max_chunks_1: int = 384,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=512,
        d_next=768,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=768,
        d_next=960,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet2_smol_proxy_360m",
        variant="hnet2_smol",
        scale="proxy_360m",
        hidden_size=960,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        intermediate_size=2560,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(8192, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        eos_token_id=0,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        checkpoint_main_layers=True,
        peak_lr=5e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        dtype=dtype,
    )


# ===========================================================================
# Scale 5: Full SmolLM3-3B (D=2048, 36L = 9x [R,R,R,N], 16Q/4KV 4:1 GQA, I=11008, V_bpe=128,256!)
# ===========================================================================


def bpe_smol_3b(*, seq_len: int = 4096, checkpoint_main_layers: bool = False, dtype: str = "bfloat16") -> HNetSmolConfig:
    """Canonical SmolLM3-3B BPE Playbook baseline (``3.075B`` params; ``262.7M`` BPE embedding table)."""
    return HNetSmolConfig(
        name="bpe_smol_3b",
        variant="bpe_smol",
        scale="smollm3_3b",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=128256,
        seq_len=seq_len,
        max_position_embeddings=max(65536, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        eos_token_id=128001,
        checkpoint_main_layers=checkpoint_main_layers,
        peak_lr=2e-4,
        min_lr=0.0,
        warmup_steps=2000,
        total_steps=4_660_000,
        dtype=dtype,
    )


def byte_smol_3b(*, seq_len: int = 4096, checkpoint_main_layers: bool = False, dtype: str = "bfloat16") -> HNetSmolConfig:
    """Isotropic byte-level SmolLM3-3B (``vocab=256``, zero Dynamic Chunking; raw byte sequence attention)."""
    return HNetSmolConfig(
        name="byte_smol_3b",
        variant="byte_smol",
        scale="smollm3_3b",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(65536, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        eos_token_id=2,
        checkpoint_main_layers=checkpoint_main_layers,
        peak_lr=2e-4,
        min_lr=0.0,
        warmup_steps=2000,
        total_steps=4_660_000,
        dtype=dtype,
    )


def hnet1_smol_3b(
    *,
    seq_len: int = 4096,
    max_chunks: int | None = None,
    checkpoint_main_layers: bool = True,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    """1-Stage H-Net SmolLM3-3B: ``m4 - Smol(36L, 3:1 RoPE:NoPE) - m4``, ``N=6``, ``~2.868B`` params.

    Frees ``262.1M`` parameters from BPE's ``128,256 x 2048`` embedding table, reallocating just
    ``54.9M`` into the ``m4`` Mamba-2 byte encoder/decoder and Dynamic Chunking router while keeping
    the exact 36-layer SmolLM3-3B ``3:1 RoPE:NoPE`` 4:1 GQA Main Network!
    """
    m_cap = max(64, ((seq_len // 4) // 64) * 64) if max_chunks is None else int(max_chunks)
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=1024,
        d_next=2048,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=m_cap,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet1_smol_3b",
        variant="hnet1_smol",
        scale="smollm3_3b",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(65536, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        eos_token_id=2,
        stages=(st0,),
        main_lr_multiplier=1.0,
        checkpoint_main_layers=checkpoint_main_layers,
        peak_lr=2e-4,
        min_lr=0.0,
        warmup_steps=2000,
        total_steps=4_660_000,
        dtype=dtype,
    )


def hnet2_smol_3b(
    *,
    seq_len: int = 4096,
    max_chunks_0: int | None = None,
    max_chunks_1: int | None = None,
    checkpoint_main_layers: bool = True,
    dtype: str = "bfloat16",
) -> HNetSmolConfig:
    """2-Stage H-Net SmolLM3-3B: ``m4 - [m1 - Smol(36L, 3:1 RoPE:NoPE) - m1] - m4``, ``N=[3, 3] -> 9x``.

    Reallocates ``90.9M`` of the freed ``262.1M`` BPE embedding budget into a full 2-stage
    Mamba-2 byte/chunk hierarchy (``D=[1024, 1536, 2048]``), still saving ``171.3M`` parameters
    vs BPE SmolLM3-3B while achieving ``9x`` byte compression before the 36L SmolLM3-3B core!
    """
    m0 = max(64, (((seq_len * 7) // 16) // 64) * 64) if max_chunks_0 is None else int(max_chunks_0)
    m1 = max(64, (((seq_len * 3) // 16) // 64) * 64) if max_chunks_1 is None else int(max_chunks_1)
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=1024,
        d_next=1536,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=m0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=1536,
        d_next=2048,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=m1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    return HNetSmolConfig(
        name="hnet2_smol_3b",
        variant="hnet2_smol",
        scale="smollm3_3b",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=max(65536, seq_len),
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        eos_token_id=2,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        checkpoint_main_layers=checkpoint_main_layers,
        peak_lr=2e-4,
        min_lr=0.0,
        warmup_steps=2000,
        total_steps=4_660_000,
        dtype=dtype,
    )


# ===========================================================================
# Preset Registry
# ===========================================================================

PRESETS: dict[str, HNetSmolConfig] = {
    # tiny_ci
    "bpe_smol_tiny_ci": bpe_smol_tiny_ci(),
    "byte_smol_tiny_ci": byte_smol_tiny_ci(),
    "hnet1_smol_tiny_ci": hnet1_smol_tiny_ci(),
    "hnet2_smol_tiny_ci": hnet2_smol_tiny_ci(),
    # gpu_smoke
    "bpe_smol_gpu_smoke": bpe_smol_gpu_smoke(),
    "byte_smol_gpu_smoke": byte_smol_gpu_smoke(),
    "hnet1_smol_gpu_smoke": hnet1_smol_gpu_smoke(),
    "hnet2_smol_gpu_smoke": hnet2_smol_gpu_smoke(),
    # proxy_135m
    "bpe_smol_proxy_135m": bpe_smol_proxy_135m(),
    "byte_smol_proxy_135m": byte_smol_proxy_135m(),
    "hnet1_smol_proxy_135m": hnet1_smol_proxy_135m(),
    "hnet2_smol_proxy_135m": hnet2_smol_proxy_135m(),
    # proxy_360m
    "bpe_smol_proxy_360m": bpe_smol_proxy_360m(),
    "byte_smol_proxy_360m": byte_smol_proxy_360m(),
    "hnet1_smol_proxy_360m": hnet1_smol_proxy_360m(),
    "hnet2_smol_proxy_360m": hnet2_smol_proxy_360m(),
    # smollm3_3b
    "bpe_smol_3b": bpe_smol_3b(),
    "byte_smol_3b": byte_smol_3b(),
    "hnet1_smol_3b": hnet1_smol_3b(),
    "hnet2_smol_3b": hnet2_smol_3b(),
}

_SCALE_SUFFIX: dict[str, str] = {
    "tiny_ci": "tiny_ci",
    "gpu_smoke": "gpu_smoke",
    "proxy_135m": "proxy_135m",
    "proxy_360m": "proxy_360m",
    "smollm3_3b": "3b",
}


def get_preset(name_or_variant: str, scale: str | None = None) -> HNetSmolConfig:
    """Look up a preset by exact name (e.g. ``'hnet2_smol_3b'``) or ``(variant, scale)``."""
    if scale is None:
        if name_or_variant not in PRESETS:
            raise KeyError(f"unknown preset {name_or_variant!r}; expected one of {sorted(PRESETS)}")
        return PRESETS[name_or_variant]
    if name_or_variant not in VARIANTS:
        raise KeyError(f"unknown variant {name_or_variant!r}; expected one of {VARIANTS}")
    if scale not in _SCALE_SUFFIX:
        raise KeyError(f"unknown scale {scale!r}; expected one of {SCALES}")
    key = f"{name_or_variant}_{_SCALE_SUFFIX[scale]}"
    return PRESETS[key]


def get_scale_presets(scale: str) -> dict[str, HNetSmolConfig]:
    """Return all 4 controlled variants (``bpe_smol``, ``byte_smol``, ``hnet1_smol``, ``hnet2_smol``) at ``scale``."""
    if scale not in _SCALE_SUFFIX:
        raise KeyError(f"unknown scale {scale!r}; expected one of {SCALES}")
    return {v: get_preset(v, scale) for v in VARIANTS}
