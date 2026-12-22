# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration and presets for Zero-PyTorch Blackwell Looped SmolLM3.

Composes HuggingFaceTB's *Smol Training Playbook* SmolLM3 architecture
(4-layer ``3:1 RoPE:NoPE`` macro-block ``[R, R, R, N]``, 4:1 GQA, SwiGLU, Pre-RMSNorm,
intra-document masking, WSD ``1-sqrt`` decay, zero weight decay on embeddings & norms)
with Huginn/Ouro weight-tied recurrent depth:

    Prelude 4L [R, R, R, N] -> Weight-Tied Core 4L [R, R, R, N] x r -> Coda 4L [R, R, R, N]

At ``r = 7`` with SmolLM3-3B layer geometry (``D=2048, 16Q/4KV, I=11008, V=128256``):
  - Effective depth: ``4 + 7*4 + 4 = 36`` layers (identical to SmolLM3-3B!)
  - Positional rhythm: ``[R, R, R, N] x 9`` (exact 27 RoPE + 9 NoPE!)
  - Unique parameters: ``~1.200B`` vs ``3.075B`` dense (``2.56x`` parameter reduction!)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from protocols import CoreSpec

__all__ = [
    "KV_MODES",
    "PRESETS",
    "LoopedSmolConfig",
    "get_preset",
    "looped_smol_3b_equiv",
    "looped_smol_gpu_smoke",
    "looped_smol_proxy_135m",
    "looped_smol_tiny_ci",
]

KV_MODES: tuple[str, ...] = ("per_step", "shared_terminal", "looped_mla")
_VALID_LR_SCHEDULES: tuple[str, ...] = ("wsd", "cosine")
_VALID_WSD_DECAYS: tuple[str, ...] = ("1-sqrt", "cosine", "linear")
_VALID_OPT_MODES: tuple[str, ...] = ("adamw", "adamw_sr")
_VALID_DTYPES: tuple[str, ...] = ("float32", "bfloat16")
_VALID_KV_BLOCK_SIZES: tuple[int, ...] = (16, 32, 64)


@dataclass(frozen=True)
class LoopedSmolConfig:
    """Complete architecture, recurrence, stability, decode-KV, and WSD training configuration."""

    name: str
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int

    # Prelude -> Weight-Tied Core (x loop_depth) -> Coda layout
    num_prelude_layers: int = 4
    num_core_layers: int = 4
    num_coda_layers: int = 4
    loop_depth: int = 2
    bptt_steps: int | None = None
    detach_prelude: bool = False
    checkpoint_core: bool = False

    # Sequence & SmolLM3 positional / stability invariants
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

    # Optional Huginn Prelude input injection: RMSNorm(alpha * h + beta * h_pre, w_adapt)
    use_input_injection: bool = True
    inject_alpha: float = 1.0
    inject_beta: float = 1.0

    # Optional Ouro / LoopLM learned per-step exit gate
    use_ouro_exit_gate: bool = False
    ouro_exit_threshold: float = 0.9
    ouro_gate_bias_init: float = -1.0

    # Decode KV-collapse & Blackwell L2 configuration
    kv_mode: str = "shared_terminal"
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    kv_block_size: int = 16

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
    core_lr_scale: float = 1.0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.intermediate_size <= 0 or self.vocab_size <= 1:
            raise ValueError("hidden_size, intermediate_size must be positive and vocab_size > 1")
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
        if self.num_prelude_layers < 0 or self.num_core_layers < 1 or self.num_coda_layers < 0:
            raise ValueError(
                f"invalid layer counts: prelude={self.num_prelude_layers}, "
                f"core={self.num_core_layers}, coda={self.num_coda_layers}"
            )
        if self.loop_depth < 1:
            raise ValueError(f"loop_depth must be >= 1, got {self.loop_depth}")
        if self.bptt_steps is not None and not (1 <= self.bptt_steps <= self.loop_depth):
            raise ValueError(f"bptt_steps ({self.bptt_steps}) must be in [1, loop_depth={self.loop_depth}]")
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
        if self.kv_mode not in KV_MODES:
            raise ValueError(f"kv_mode must be in {KV_MODES}, got {self.kv_mode!r}")
        if self.kv_block_size not in _VALID_KV_BLOCK_SIZES:
            raise ValueError(f"kv_block_size must be in {_VALID_KV_BLOCK_SIZES}, got {self.kv_block_size}")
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
        if self.core_lr_scale <= 0.0:
            raise ValueError(f"core_lr_scale must be positive, got {self.core_lr_scale}")
        if not (0.0 < self.ouro_exit_threshold <= 1.0):
            raise ValueError(f"ouro_exit_threshold must be in (0, 1], got {self.ouro_exit_threshold}")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def num_unique_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers + self.num_coda_layers

    @property
    def effective_depth(self) -> int:
        """Total transformer blocks executed in one forward pass."""
        return self.num_prelude_layers + self.loop_depth * self.num_core_layers + self.num_coda_layers

    @property
    def effective_bptt_steps(self) -> int:
        """Number of final recurrent iterations receiving backpropagated gradients."""
        return self.loop_depth if self.bptt_steps is None else int(self.bptt_steps)

    @property
    def is_truncated_bptt(self) -> bool:
        return self.effective_bptt_steps < self.loop_depth

    @property
    def has_detached_prelude(self) -> bool:
        """True when truncated BPTT severs all gradient paths back to the Prelude layers."""
        return self.is_truncated_bptt and (self.detach_prelude or not self.use_input_injection)

    def core_spec(self) -> CoreSpec:
        """Build the frozen Round 103/104 ``CoreSpec`` describing the recurrent Core."""
        return CoreSpec(
            hidden_size=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            num_unique_layers=self.num_core_layers,
            effective_depth=self.loop_depth * self.num_core_layers,
            no_rope_layer_interval=self.no_rope_layer_interval,
            loop_depth=self.loop_depth,
            loop_core_layers=self.num_core_layers,
            rms_norm_eps=self.rms_norm_eps,
        )

    def section_layer_uses_rope(self, section: str, local_idx: int) -> bool:
        """Return ``True`` if layer ``local_idx`` in ``section`` (prelude/core/coda) applies RoPE.

        When ``num_prelude_layers`` and ``num_core_layers`` are multiples of
        ``no_rope_layer_interval`` (the SmolLM3 ``4L`` macro-block design), EVERY loop depth
        ``r in {1, 2, 4, 7, ...}`` preserves exact ``3:1 RoPE:NoPE`` across the full unrolled stack.
        """
        if section == "prelude":
            if not (0 <= local_idx < self.num_prelude_layers):
                raise IndexError(f"prelude layer_idx {local_idx} out of range")
            offset = 0
        elif section == "core":
            if not (0 <= local_idx < self.num_core_layers):
                raise IndexError(f"core layer_idx {local_idx} out of range")
            offset = self.num_prelude_layers
        elif section == "coda":
            if not (0 <= local_idx < self.num_coda_layers):
                raise IndexError(f"coda layer_idx {local_idx} out of range")
            offset = self.num_prelude_layers + self.loop_depth * self.num_core_layers
        else:
            raise ValueError(f"unknown section {section!r}; expected 'prelude', 'core', or 'coda'")
        if self.no_rope_layer_interval == 0:
            return True
        return ((offset + local_idx + 1) % self.no_rope_layer_interval) != 0

    def prelude_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("prelude", i) for i in range(self.num_prelude_layers))

    def core_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("core", i) for i in range(self.num_core_layers))

    def coda_rope_schedule(self) -> tuple[bool, ...]:
        return tuple(self.section_layer_uses_rope("coda", i) for i in range(self.num_coda_layers))

    def effective_rope_schedule(self) -> tuple[bool, ...]:
        """Full unrolled boolean RoPE/NoPE schedule across ``Prelude + Core * r + Coda``."""
        return self.prelude_rope_schedule() + (self.core_rope_schedule() * self.loop_depth) + self.coda_rope_schedule()

    def any_uses_rope(self) -> bool:
        return any(self.effective_rope_schedule())

    def per_layer_parameter_count(self) -> int:
        """Exact parameter count of one SmolLM3 transformer block."""
        d = self.hidden_size
        hq_d = self.num_attention_heads * self.head_dim
        hkv_d = self.num_key_value_heads * self.head_dim
        inter = self.intermediate_size
        attn = (hq_d * d) + (hkv_d * d) + (hkv_d * d) + (d * hq_d)
        qk = (2 * self.head_dim) if self.qk_norm else 0
        mlp = 3 * inter * d
        norms = 2 * d
        return attn + qk + mlp + norms

    def parameter_count(self) -> int:
        """Exact trainable unique parameter count of the complete ``LoopedSmolModel``."""
        d = self.hidden_size
        embed = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else (self.vocab_size * d)
        blocks = self.num_unique_layers * self.per_layer_parameter_count()
        adapt = d if self.use_input_injection else 0
        ouro = (d + 1) if self.use_ouro_exit_gate else 0
        final_norm = d
        return embed + lm_head + blocks + adapt + ouro + final_norm

    def core_parameter_count(self) -> int:
        """Exact trainable parameter count of the recurrent Core block (L2-resident working set)."""
        d = self.hidden_size
        blocks = self.num_core_layers * self.per_layer_parameter_count()
        adapt = d if self.use_input_injection else 0
        ouro = (d + 1) if self.use_ouro_exit_gate else 0
        return blocks + adapt + ouro

    def core_weight_bytes_bf16(self) -> int:
        """Exact BF16 parameter footprint of the recurrent Core (excluding exit-gate FP32 bias)."""
        d = self.hidden_size
        blocks = self.num_core_layers * self.per_layer_parameter_count()
        adapt = d if self.use_input_injection else 0
        return (blocks + adapt) * 2

    def active_flops_per_token(self, seq_len: int | None = None, *, include_attention: bool = True) -> float:
        """Analytical training FLOPs per token (fwd + bwd) accounting for ``effective_depth`` & TBPTT."""
        t = self.seq_len if seq_len is None else int(seq_len)
        d = self.hidden_size
        hq_d = self.num_attention_heads * self.head_dim
        hkv_d = self.num_key_value_heads * self.head_dim
        inter = self.intermediate_size
        per_block_linear = (hq_d * d) + 2 * (hkv_d * d) + (d * hq_d) + 3 * (inter * d)
        lm_head = self.vocab_size * d

        # Forward runs all effective_depth layers; backward runs only differentiated layers!
        fwd_layers = self.effective_depth
        if self.is_truncated_bptt:
            bwd_pre = 0 if self.has_detached_prelude else self.num_prelude_layers
            bwd_layers = bwd_pre + self.effective_bptt_steps * self.num_core_layers + self.num_coda_layers
        else:
            bwd_layers = fwd_layers

        # Linear FLOPs: 2*N fwd + 4*N bwd
        flops = (2.0 * float(fwd_layers) + 4.0 * float(bwd_layers)) * float(per_block_linear) + 6.0 * float(lm_head)
        if include_attention:
            # Causal self-attention: 2*Hq*Dh*T fwd + 4*Hq*Dh*T bwd (with 0.5 causal factor -> 1x fwd, 2x bwd)
            attn_per_layer_fwd = 2.0 * float(self.num_attention_heads) * float(self.head_dim) * float(t)
            flops += (1.0 * float(fwd_layers) + 2.0 * float(bwd_layers)) * attn_per_layer_fwd
        return flops

    def with_overrides(self, **kwargs: Any) -> LoopedSmolConfig:
        """Return a copy with controlled overrides (Playbook 1-variable-at-a-time discipline)."""
        return replace(self, **kwargs)

    def with_loop_depth(
        self,
        loop_depth: int,
        *,
        bptt_steps: int | None = None,
        name: str | None = None,
    ) -> LoopedSmolConfig:
        """Extend or change recurrent loop depth while keeping 100% identical parameter shapes."""
        new_name = self.name if name is None else name
        eff_bptt = bptt_steps if bptt_steps is not None else (
            None if self.bptt_steps is None else min(self.bptt_steps, int(loop_depth))
        )
        return replace(self, name=new_name, loop_depth=int(loop_depth), bptt_steps=eff_bptt)

    def as_dense_depth_matched(self, *, name: str | None = None) -> LoopedSmolConfig:
        """Construct the depth-matched dense SmolLM3 baseline (``r=1``, ``L = effective_depth``)."""
        return replace(
            self,
            name=f"{self.name}_dense_L{self.effective_depth}" if name is None else name,
            num_prelude_layers=0,
            num_core_layers=self.effective_depth,
            num_coda_layers=0,
            loop_depth=1,
            bptt_steps=None,
            use_input_injection=False,
            use_ouro_exit_gate=False,
        )

    def as_dense_param_matched(self, *, name: str | None = None) -> LoopedSmolConfig:
        """Construct the parameter-matched dense SmolLM3 baseline (``r=1``, ``L = num_unique_layers``)."""
        return replace(
            self,
            name=f"{self.name}_dense_L{self.num_unique_layers}" if name is None else name,
            num_prelude_layers=0,
            num_core_layers=self.num_unique_layers,
            num_coda_layers=0,
            loop_depth=1,
            bptt_steps=None,
            use_input_injection=False,
            use_ouro_exit_gate=False,
        )

    def diff_from(self, baseline: LoopedSmolConfig) -> dict[str, dict[str, Any]]:
        """Field-level diff vs ``baseline`` for Playbook ablation audit trails."""
        a = asdict(baseline)
        b = asdict(self)
        return {k: {"baseline": a[k], "variant": b[k]} for k in a if a[k] != b[k]}

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        sched = self.effective_rope_schedule()
        out["head_dim"] = self.head_dim
        out["gqa_ratio"] = self.gqa_ratio
        out["num_unique_layers"] = self.num_unique_layers
        out["effective_depth"] = self.effective_depth
        out["effective_bptt_steps"] = self.effective_bptt_steps
        out["parameter_count"] = self.parameter_count()
        out["core_parameter_count"] = self.core_parameter_count()
        out["core_weight_mib_bf16"] = round(self.core_weight_bytes_bf16() / float(1 << 20), 3)
        out["num_effective_rope_layers"] = sum(sched)
        out["num_effective_nope_layers"] = len(sched) - sum(sched)
        return out


# ---------------------------------------------------------------------------
# Presets (Tiny CI, Blackwell GPU Smoke, 135M Proxy, SmolLM3-3B Equivalent)
# ---------------------------------------------------------------------------


def looped_smol_tiny_ci(*, loop_depth: int = 2) -> LoopedSmolConfig:
    """Fast CPU CI preset with full ``Prelude 4L -> Core 4L x r -> Coda 4L`` ``3:1 RoPE:NoPE`` & 4:1 GQA."""
    return LoopedSmolConfig(
        name="looped_smol_tiny_ci",
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        vocab_size=64,
        num_prelude_layers=4,
        num_core_layers=4,
        num_coda_layers=4,
        loop_depth=int(loop_depth),
        bptt_steps=None,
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
        use_input_injection=True,
        inject_alpha=1.0,
        inject_beta=1.0,
        use_ouro_exit_gate=False,
        kv_mode="shared_terminal",
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        kv_block_size=16,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.25,
        peak_lr=5e-3,
        min_lr=5e-4,
        warmup_steps=4,
        total_steps=24,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="float32",
    )


def looped_smol_gpu_smoke(*, loop_depth: int = 2) -> LoopedSmolConfig:
    """Fast Blackwell GPU preset (RTX 5070 Ti / B200 / B300) aligned to 128-token attention tiles & ``head_dim=64``.

    Uses ``Prelude 4L -> Core 4L x r -> Coda 4L`` (12 unique layers, 4:1 GQA, BF16, ``seq_len=256``).
    """
    return LoopedSmolConfig(
        name="looped_smol_gpu_smoke",
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=512,
        vocab_size=512,
        num_prelude_layers=4,
        num_core_layers=4,
        num_coda_layers=4,
        loop_depth=int(loop_depth),
        bptt_steps=None,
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
        use_input_injection=True,
        inject_alpha=1.0,
        inject_beta=1.0,
        use_ouro_exit_gate=False,
        kv_mode="shared_terminal",
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        kv_block_size=16,
        lr_schedule="wsd",
        wsd_decay_style="1-sqrt",
        wsd_decay_fraction=0.20,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=4,
        total_steps=32,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-8,
        weight_decay=0.1,
        max_grad_norm=1.0,
        optimizer_mode="adamw",
        dtype="bfloat16",
    )


def looped_smol_proxy_135m(*, loop_depth: int = 6) -> LoopedSmolConfig:
    """SmolLM2-135M proxy geometry looped to ``32L`` effective depth (``~70.8M`` unique params, ``27.0 MiB`` BF16 core).

    Its 4-layer BF16 core (``27.0 MiB``) fits comfortably inside RTX 5070 Ti's 64 MiB L2 cache
    and B200's 126 MiB L2 cache for single-launch L2-resident ``WHILE`` decode!
    """
    return LoopedSmolConfig(
        name="looped_smol_proxy_135m",
        hidden_size=576,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        vocab_size=49152,
        num_prelude_layers=4,
        num_core_layers=4,
        num_coda_layers=4,
        loop_depth=int(loop_depth),
        bptt_steps=2,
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
        use_input_injection=True,
        inject_alpha=1.0,
        inject_beta=1.0,
        use_ouro_exit_gate=False,
        kv_mode="shared_terminal",
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        kv_block_size=16,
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
    )


def looped_smol_3b_equiv(*, loop_depth: int = 7, bptt_steps: int | None = None) -> LoopedSmolConfig:
    """SmolLM3-3B depth-equivalent Looped SmolLM3: ``4 + 7*4 + 4 = 36`` effective layers, ``~1.200B`` unique params.

    Exact SmolLM3-3B Playbook geometry (``D=2048, 16Q/4KV 4:1 GQA, head_dim=128, I=11008, V=128256,
    3:1 RoPE:NoPE, seq_len=4096, WSD 1-sqrt 10% decay``) with ``2.56x`` fewer unique weights than
    dense SmolLM3-3B (``1.200B`` vs ``3.075B``) and identical ``[R, R, R, N] x 9`` positional rhythm!
    """
    return LoopedSmolConfig(
        name="looped_smol_3b_equiv",
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=11008,
        vocab_size=128256,
        num_prelude_layers=4,
        num_core_layers=4,
        num_coda_layers=4,
        loop_depth=int(loop_depth),
        bptt_steps=bptt_steps,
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
        use_input_injection=True,
        inject_alpha=1.0,
        inject_beta=1.0,
        use_ouro_exit_gate=False,
        kv_mode="shared_terminal",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_block_size=16,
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
    )


PRESETS: dict[str, LoopedSmolConfig] = {
    "looped_smol_tiny_ci": looped_smol_tiny_ci(),
    "looped_smol_gpu_smoke": looped_smol_gpu_smoke(),
    "looped_smol_proxy_135m": looped_smol_proxy_135m(),
    "looped_smol_3b_equiv": looped_smol_3b_equiv(),
}


def get_preset(name: str) -> LoopedSmolConfig:
    """Look up a named ``LoopedSmolConfig`` preset."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return PRESETS[name]
