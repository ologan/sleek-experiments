# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration presets for the Zero-PyTorch Blackwell Smol Training Playbook implementation.

Grounded in HuggingFaceTB's *The Smol Training Playbook: The Secrets to Building World-Class LLMs*
(cloned locally for reference at ``/data/agent/sleek/src/smol-training-playbook``) and official
``SmolLM3-3B`` / ``SmolLM2-135M`` / ``SmolLM2-360M`` / Playbook 1B ablation baseline geometries.

Includes a clean ``loop_depth`` / ``loop_core_layers`` / ``loop_bptt_steps`` hook preparing
directly for **Looped SmolLM3** (combining SmolLM3's 4-layer ``3:1 RoPE:NoPE`` macro-block with
weight-tied recurrent-depth execution and truncated BPTT).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

__all__ = [
    "PRESETS",
    "SmolPlaybookConfig",
    "get_preset",
    "smol_ablation_1b",
    "smol_gpu_smoke",
    "smol_proxy_135m",
    "smol_proxy_360m",
    "smol_tiny_ci",
    "smollm3_3b",
]

_VALID_LR_SCHEDULES: tuple[str, ...] = ("wsd", "cosine")
_VALID_WSD_DECAYS: tuple[str, ...] = ("1-sqrt", "cosine", "linear")
_VALID_OPT_MODES: tuple[str, ...] = ("adamw", "adamw_sr")
_VALID_DTYPES: tuple[str, ...] = ("float32", "bfloat16")


@dataclass(frozen=True)
class SmolPlaybookConfig:
    """Complete architecture, stability, optimizer, and Looped-SmolLM3 configuration.

    Architecture invariants follow the Smol Training Playbook:
      - GQA (default 4:1 ratio in SmolLM3-3B: 16 Q heads, 4 KV heads, ``head_dim=128``)
      - Hybrid ``3:1 RoPE:NoPE`` (``no_rope_layer_interval=4`` -> NoPE every 4th layer:
        layers ``3, 7, 11, ..., 35`` omit RoPE, matching ``no_rope_layers=[1, 1, 1, 0, ...]``)
      - Intra-document causal masking (``use_doc_masking=True``) + RoPE position reset at EOS
      - Tied embeddings by default (``tie_word_embeddings=True``)
      - Pre-norm RMSNorm + SwiGLU FFN
      - Optional stability ablations: ``qk_norm``, ``z_loss_coeff``, ``no_weight_decay_on_embeddings``
      - Optional Looped SmolLM3 hook: ``loop_depth >= 1``, ``loop_core_layers = 4``, ``loop_bptt_steps``
    """

    name: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int = 4096
    seq_len: int = 4096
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

    # Training & optimizer recipe (Playbook §"Optimizer and Training Hyperparameters")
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
    dtype: str = "float32"

    # Looped SmolLM3 design hook (standard dense SmolLM3 when loop_depth == 1)
    loop_depth: int = 1
    loop_core_layers: int = 4
    loop_bptt_steps: int | None = None
    checkpoint_layers: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("hidden_size and num_hidden_layers must be positive")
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
        if self.intermediate_size <= 0 or self.vocab_size <= 1:
            raise ValueError("intermediate_size must be positive and vocab_size > 1")
        if self.seq_len <= 0 or self.max_position_embeddings < self.seq_len:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be in [1, max_position_embeddings={self.max_position_embeddings}]"
            )
        if self.no_rope_layer_interval < 0:
            raise ValueError(f"no_rope_layer_interval must be >= 0, got {self.no_rope_layer_interval}")
        if self.rms_norm_eps <= 0.0 or self.rope_theta <= 0.0 or self.init_std <= 0.0:
            raise ValueError("rms_norm_eps, rope_theta, and init_std must be positive")
        if self.z_loss_coeff < 0.0:
            raise ValueError(f"z_loss_coeff must be >= 0, got {self.z_loss_coeff}")
        if not (0 <= self.eos_token_id < self.vocab_size):
            raise ValueError(f"eos_token_id ({self.eos_token_id}) must be in [0, vocab_size={self.vocab_size})")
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
        if self.loop_depth < 1:
            raise ValueError(f"loop_depth must be >= 1, got {self.loop_depth}")
        if self.loop_depth > 1:
            if not (1 <= self.loop_core_layers <= self.num_hidden_layers):
                raise ValueError(
                    f"when loop_depth > 1, loop_core_layers ({self.loop_core_layers}) must be in "
                    f"[1, num_hidden_layers={self.num_hidden_layers}]"
                )
            if self.loop_bptt_steps is not None and not (1 <= self.loop_bptt_steps <= self.loop_depth):
                raise ValueError(
                    f"loop_bptt_steps ({self.loop_bptt_steps}) must be in [1, loop_depth={self.loop_depth}]"
                )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def num_prelude_layers(self) -> int:
        if self.loop_depth == 1:
            return 0
        return (self.num_hidden_layers - self.loop_core_layers) // 2

    @property
    def num_coda_layers(self) -> int:
        if self.loop_depth == 1:
            return 0
        return self.num_hidden_layers - self.num_prelude_layers - self.loop_core_layers

    @property
    def effective_depth(self) -> int:
        """Total transformer blocks executed in forward pass (unrolled across ``loop_depth``)."""
        if self.loop_depth == 1:
            return self.num_hidden_layers
        return self.num_prelude_layers + self.loop_depth * self.loop_core_layers + self.num_coda_layers

    def layer_uses_rope(self, layer_idx: int) -> bool:
        """Return ``True`` if unique layer ``layer_idx`` applies RoPE, ``False`` if NoPE.

        Matches SmolLM3's ``no_rope_layer_interval = 4`` convention:
          - ``no_rope_layer_interval == 0`` -> full RoPE on every layer
          - ``no_rope_layer_interval == 4`` -> ``[True, True, True, False, ...]`` (3:1 RoPE:NoPE)
        """
        if not (0 <= layer_idx < self.num_hidden_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        if self.no_rope_layer_interval == 0:
            return True
        return ((layer_idx + 1) % self.no_rope_layer_interval) != 0

    def rope_schedule(self) -> tuple[bool, ...]:
        """Per-unique-layer boolean schedule (``True`` = RoPE, ``False`` = NoPE)."""
        return tuple(self.layer_uses_rope(i) for i in range(self.num_hidden_layers))

    def execution_layer_indices(self) -> tuple[int, ...]:
        """Ordered sequence of unique layer indices executed during one forward pass."""
        if self.loop_depth == 1:
            return tuple(range(self.num_hidden_layers))
        n_pre = self.num_prelude_layers
        core_start = n_pre
        core_end = n_pre + self.loop_core_layers
        pre = tuple(range(0, core_start))
        core = tuple(range(core_start, core_end))
        coda = tuple(range(core_end, self.num_hidden_layers))
        return pre + (core * self.loop_depth) + coda

    def effective_rope_schedule(self) -> tuple[bool, ...]:
        """Unrolled boolean RoPE/NoPE schedule across the full executed depth."""
        return tuple(self.layer_uses_rope(idx) for idx in self.execution_layer_indices())

    def parameter_count(self) -> int:
        """Exact trainable parameter count (unique weights; matches Playbook ``count_parameters``)."""
        d = self.hidden_size
        hq_d = self.num_attention_heads * self.head_dim
        hkv_d = self.num_key_value_heads * self.head_dim
        inter = self.intermediate_size

        embed = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else (self.vocab_size * d)
        per_layer_attn = (hq_d * d) + (hkv_d * d) + (hkv_d * d) + (d * hq_d)
        per_layer_qk_norm = (2 * self.head_dim) if self.qk_norm else 0
        per_layer_mlp = 3 * inter * d  # gate, up, down (SwiGLU)
        per_layer_norms = 2 * d  # pre-attn + pre-mlp RMSNorm
        per_layer = per_layer_attn + per_layer_qk_norm + per_layer_mlp + per_layer_norms
        final_norm = d
        return embed + lm_head + self.num_hidden_layers * per_layer + final_norm

    def non_embedding_parameter_count(self) -> int:
        """Unique transformer block parameters excluding token embedding table."""
        embed = self.vocab_size * self.hidden_size
        return self.parameter_count() - embed

    def active_flops_per_token(self, seq_len: int | None = None, *, include_attention: bool = True) -> float:
        """Analytical training FLOPs per token (forward + backward = 3x forward).

        Accounts for ``effective_depth`` (so ``loop_depth > 1`` reflects true recurrent compute!)
        and optionally adds the quadratic ``12 * L_eff * H_q * D * T`` attention term.
        """
        t = self.seq_len if seq_len is None else int(seq_len)
        d = self.hidden_size
        hq_d = self.num_attention_heads * self.head_dim
        hkv_d = self.num_key_value_heads * self.head_dim
        inter = self.intermediate_size
        per_block_linear_params = (hq_d * d) + 2 * (hkv_d * d) + (d * hq_d) + 3 * (inter * d)
        lm_head_params = self.vocab_size * d
        active_linear_params = self.effective_depth * per_block_linear_params + lm_head_params
        flops = 6.0 * float(active_linear_params)
        if include_attention:
            # Causal self-attention: fwd = 2 * H_q * T * D per token (causal halves 4*T*D -> 2*T*D)
            # or standard dense convention 12 * L * H_q * D * T (with 0.5 causal factor -> 6 * L * H_q * D * T).
            flops += 6.0 * float(self.effective_depth) * float(self.num_attention_heads) * float(self.head_dim) * float(t)
        return flops

    def playbook_6n_flops_per_token(self) -> float:
        """Playbook §'Optimizing Training Throughput' 6*N approximation (scaled by loop depth if looped)."""
        if self.loop_depth == 1:
            return 6.0 * float(self.parameter_count())
        # Count core params once per recurrent step
        d = self.hidden_size
        per_layer = (
            (self.num_attention_heads * self.head_dim * d) * 2
            + (self.num_key_value_heads * self.head_dim * d) * 2
            + 3 * self.intermediate_size * d
            + 2 * d
            + (2 * self.head_dim if self.qk_norm else 0)
        )
        active_n = self.parameter_count() + (self.loop_depth - 1) * self.loop_core_layers * per_layer
        return 6.0 * float(active_n)

    def with_overrides(self, **kwargs: Any) -> "SmolPlaybookConfig":
        """Return a new config with controlled 1-variable-at-a-time overrides."""
        return replace(self, **kwargs)

    def diff_from(self, baseline: "SmolPlaybookConfig") -> dict[str, dict[str, Any]]:
        """Return exact field-level diff vs ``baseline`` (Playbook Rule: change one thing at a time)."""
        a = asdict(baseline)
        b = asdict(self)
        return {k: {"baseline": a[k], "variant": b[k]} for k in a if a[k] != b[k]}

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["head_dim"] = self.head_dim
        out["gqa_ratio"] = self.gqa_ratio
        out["effective_depth"] = self.effective_depth
        out["parameter_count"] = self.parameter_count()
        out["num_rope_layers"] = sum(self.rope_schedule())
        out["num_nope_layers"] = len(self.rope_schedule()) - sum(self.rope_schedule())
        return out


# ---------------------------------------------------------------------------
# Grounded Playbook Presets
# ---------------------------------------------------------------------------


def smollm3_3b() -> SmolPlaybookConfig:
    """Exact SmolLM3-3B production geometry from the Smol Training Playbook & HF config.json.

    3.075B params (tied), 36 layers, hidden=2048, 16 Q / 4 KV heads (4:1 GQA, head_dim=128),
    intermediate=11008 (SwiGLU), vocab=128256, 3:1 RoPE:NoPE (9 NoPE + 27 RoPE layers),
    intra-doc masking, WSD 10% decay, AdamW(b1=0.9, b2=0.95, wd=0.1, clip=1.0), peak_lr=2e-4.
    Stage 1 trains at 4k context (``rope_theta=50_000``) before ABF 32k (2M) / 64k (5M) & YaRN 128k.
    """
    return SmolPlaybookConfig(
        name="smollm3_3b",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=128256,
        max_position_embeddings=65536,
        seq_len=4096,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=128001,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.10,
        peak_lr=2e-4,
        min_lr=0.0,
        warmup_steps=2000,
        total_steps=4_660_000,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
        loop_depth=1,
        loop_core_layers=4,
    )


def smol_ablation_1b() -> SmolPlaybookConfig:
    """Playbook §'Ablation Setup' 1B Llama-3.2-1B-like baseline (1.24B tied, 16 layers, 4:1 GQA)."""
    return SmolPlaybookConfig(
        name="smol_ablation_1b",
        hidden_size=2048,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=8192,
        vocab_size=128256,
        max_position_embeddings=4096,
        seq_len=4096,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-5,
        rope_theta=50_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=128001,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.10,
        peak_lr=5e-4,
        min_lr=5e-5,
        warmup_steps=2000,
        total_steps=20_000,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
        loop_depth=1,
        loop_core_layers=4,
    )


def smol_proxy_360m() -> SmolPlaybookConfig:
    """SmolLM2-360M small-proxy ablation scale (361.8M tied, 32 layers = 8x 4-layer RoPE:NoPE blocks)."""
    return SmolPlaybookConfig(
        name="smol_proxy_360m",
        hidden_size=960,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        intermediate_size=2560,
        vocab_size=49152,
        max_position_embeddings=8192,
        seq_len=2048,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=0,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.10,
        peak_lr=5e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
        loop_depth=1,
        loop_core_layers=4,
    )


def smol_proxy_135m() -> SmolPlaybookConfig:
    """SmolLM2-135M small-proxy ablation scale (134.5M tied, 30 layers, 3:1 GQA)."""
    return SmolPlaybookConfig(
        name="smol_proxy_135m",
        hidden_size=576,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=49152,
        max_position_embeddings=8192,
        seq_len=2048,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-5,
        rope_theta=100_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=0,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.10,
        peak_lr=6e-4,
        min_lr=0.0,
        warmup_steps=500,
        total_steps=10_000,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
        loop_depth=1,
        loop_core_layers=4,
    )


def smol_gpu_smoke() -> SmolPlaybookConfig:
    """Fast Blackwell GPU / Modal B200 & B300 verification & MFU benchmark preset.

    Uses ``head_dim=64``, 4:1 GQA (4 Q / 1 KV), 4 layers (one complete 3:1 RoPE:NoPE block),
    ``seq_len=256`` (multiple of 128-token Blackwell attention tiles), BF16 weights.
    """
    return SmolPlaybookConfig(
        name="smol_gpu_smoke",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=512,
        vocab_size=512,
        max_position_embeddings=512,
        seq_len=256,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=2,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.20,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=40,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
        loop_depth=1,
        loop_core_layers=4,
    )


def smol_tiny_ci() -> SmolPlaybookConfig:
    """Fast CPU CI preset preserving exact 4:1 GQA and a full 4-layer 3:1 RoPE:NoPE block."""
    return SmolPlaybookConfig(
        name="smol_tiny_ci",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=64,
        max_position_embeddings=64,
        seq_len=16,
        no_rope_layer_interval=4,
        tie_word_embeddings=True,
        use_doc_masking=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        qk_norm=False,
        z_loss_coeff=0.0,
        no_weight_decay_on_embeddings=True,
        init_std=0.02,
        eos_token_id=2,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.20,
        peak_lr=5e-3,
        min_lr=5e-4,
        warmup_steps=4,
        total_steps=30,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="float32",
        loop_depth=1,
        loop_core_layers=4,
    )


PRESETS: dict[str, SmolPlaybookConfig] = {
    "smollm3_3b": smollm3_3b(),
    "smol_ablation_1b": smol_ablation_1b(),
    "smol_proxy_360m": smol_proxy_360m(),
    "smol_proxy_135m": smol_proxy_135m(),
    "smol_gpu_smoke": smol_gpu_smoke(),
    "smol_tiny_ci": smol_tiny_ci(),
}


def get_preset(name: str) -> SmolPlaybookConfig:
    """Look up a named ``SmolPlaybookConfig`` preset."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return PRESETS[name]
