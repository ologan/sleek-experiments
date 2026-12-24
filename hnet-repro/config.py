# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration dataclasses and presets for zero-PyTorch Blackwell H-Net reproduction.

Clean-room specification following:
  - *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (arXiv:2507.07955)
  - *From Tokens to Bytes* Parts 1-2

Supports raw UTF-8 byte vocabulary (``vocab_size=256``, zero BPE tokenizer), 1-stage
(``m4 - T - m4``) and 2-stage (``m4 - [m1 - T - m1] - m4``) hierarchies, static per-stage
``max_chunks`` capacities for zero-sync ``CUDAGraph`` static-slab execution, per-stage
target compression ratios and LR multipliers, and exact parameter-count accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "PRESETS",
    "HNetConfig",
    "HNetMamba2Config",
    "HNetStageConfig",
    "HNetTransformerConfig",
    "get_preset",
    "hnet1_1b_plan",
    "hnet1_gpu_smoke",
    "hnet1_tiny_ci",
    "hnet2_3b_plan",
    "hnet2_gpu_smoke",
    "hnet2_tiny_ci",
]

_VALID_RESIDUAL_INITS = ("small", "identity", "zero")
_VALID_RESIDUAL_DTYPES = ("bfloat16", "float32")
_VALID_STE_MODES = ("straight_through", "exact_c", "no_ste")


@dataclass(frozen=True)
class HNetMamba2Config:
    """Configuration for a Mamba-2 SSD block used in H-Net byte/chunk encoders & decoders."""

    d_model: int
    d_state: int = 64
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    chunk_size: int = 64
    rms_norm_eps: float = 1e-5
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    a_init_range: tuple[float, float] = (1.0, 16.0)
    init_std: float = 0.02
    use_rmsnorm_gated: bool = False

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"HNetMamba2Config.d_model must be > 0, got {self.d_model}")
        if self.expand <= 0:
            raise ValueError(f"HNetMamba2Config.expand must be > 0, got {self.expand}")
        if self.headdim <= 0 or (self.d_inner % self.headdim) != 0:
            raise ValueError(
                f"HNetMamba2Config: d_inner={self.d_inner} must be divisible by headdim={self.headdim}"
            )
        if self.ngroups <= 0 or (self.nheads % self.ngroups) != 0:
            raise ValueError(
                f"HNetMamba2Config: nheads={self.nheads} must be divisible by ngroups={self.ngroups}"
            )
        if self.d_state <= 0:
            raise ValueError(f"HNetMamba2Config.d_state must be > 0, got {self.d_state}")
        if self.d_conv not in (2, 3, 4):
            raise ValueError(f"HNetMamba2Config.d_conv must be in (2, 3, 4), got {self.d_conv}")
        if self.chunk_size <= 0:
            raise ValueError(f"HNetMamba2Config.chunk_size must be > 0, got {self.chunk_size}")
        if not (0.0 < self.a_init_range[0] <= self.a_init_range[1]):
            raise ValueError(f"HNetMamba2Config.a_init_range must satisfy 0 < lo <= hi, got {self.a_init_range}")

    @property
    def d_inner(self) -> int:
        return int(self.d_model) * int(self.expand)

    @property
    def nheads(self) -> int:
        return self.d_inner // int(self.headdim)

    @property
    def d_conv_ch(self) -> int:
        """Channels passed through causal depthwise conv1d: ``x (d_inner) + B (G*N) + C (G*N)``."""
        return self.d_inner + 2 * int(self.ngroups) * int(self.d_state)

    @property
    def d_in_proj(self) -> int:
        """Total output width of ``in_proj``: ``z (d_inner) + xBC (d_conv_ch) + dt (nheads)``."""
        return self.d_inner + self.d_conv_ch + self.nheads

    def parameter_count(self) -> int:
        """Exact trainable parameter count of one Mamba-2 block."""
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
            + (self.d_inner if self.use_rmsnorm_gated else 0)  # ssd_norm_w
            + d * self.d_inner  # out_proj
        )


@dataclass(frozen=True)
class HNetTransformerConfig:
    """Configuration for the coarse-level Transformer Main Network ``T``."""

    d_model: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    no_rope_layer_interval: int | None = None
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.num_layers <= 0:
            raise ValueError(
                f"HNetTransformerConfig requires d_model > 0 and num_layers > 0, "
                f"got d_model={self.d_model}, num_layers={self.num_layers}"
            )
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(
                f"HNetTransformerConfig: num_heads={self.num_heads} must be divisible by "
                f"num_kv_heads={self.num_kv_heads}"
            )
        if self.head_dim <= 0 or (self.head_dim % 2) != 0:
            raise ValueError(f"HNetTransformerConfig.head_dim must be even and > 0, got {self.head_dim}")
        if self.num_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"HNetTransformerConfig: num_heads * head_dim ({self.num_heads * self.head_dim}) "
                f"!= d_model ({self.d_model})"
            )
        if self.intermediate_size <= 0:
            raise ValueError(f"HNetTransformerConfig.intermediate_size must be > 0, got {self.intermediate_size}")
        if self.no_rope_layer_interval is not None and self.no_rope_layer_interval <= 0:
            raise ValueError(
                f"HNetTransformerConfig.no_rope_layer_interval must be > 0 or None, got {self.no_rope_layer_interval}"
            )

    def layer_uses_rope(self, layer_idx: int) -> bool:
        if self.no_rope_layer_interval is None:
            return True
        return ((int(layer_idx) + 1) % int(self.no_rope_layer_interval)) != 0

    def parameter_count(self) -> int:
        """Exact trainable parameter count of the Transformer Main Network."""
        d = int(self.d_model)
        hq_d = int(self.num_heads) * int(self.head_dim)
        hkv_d = int(self.num_kv_heads) * int(self.head_dim)
        inter = int(self.intermediate_size)
        per_layer = (
            d  # norm1
            + hq_d * d  # wq
            + hkv_d * d  # wk
            + hkv_d * d  # wv
            + d * hq_d  # wo
            + d  # norm2
            + inter * d  # wgate
            + inter * d  # wup
            + d * inter  # wdown
        )
        return int(self.num_layers) * per_layer + d  # + main final_norm


@dataclass(frozen=True)
class HNetStageConfig:
    """Configuration for one hierarchical Dynamic Chunking stage (Encoder -> DC -> Inner -> DeChunk -> Decoder)."""

    stage_idx: int
    d_model: int
    d_next: int
    num_encoder_layers: int
    num_decoder_layers: int
    target_ratio: float
    max_chunks: int
    lr_multiplier: float
    mamba2: HNetMamba2Config
    ratio_loss_weight: float = 0.03
    residual_proj_init: str = "small"
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02
    use_dechunk_norm: bool = True
    add_encoder_final_norm: bool = False
    use_pad_dimension: bool = False
    residual_proj_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.stage_idx < 0:
            raise ValueError(f"HNetStageConfig.stage_idx must be >= 0, got {self.stage_idx}")
        if self.d_model <= 0 or self.d_next < self.d_model:
            raise ValueError(
                f"HNetStageConfig requires 0 < d_model ({self.d_model}) <= d_next ({self.d_next})"
            )
        if self.mamba2.d_model != self.d_model:
            raise ValueError(
                f"HNetStageConfig: mamba2.d_model ({self.mamba2.d_model}) != stage d_model ({self.d_model})"
            )
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ValueError(
                f"HNetStageConfig requires >= 1 encoder and decoder layer, "
                f"got enc={self.num_encoder_layers}, dec={self.num_decoder_layers}"
            )
        if self.target_ratio <= 1.0:
            raise ValueError(f"HNetStageConfig.target_ratio must be > 1.0, got {self.target_ratio}")
        if self.max_chunks < 1:
            raise ValueError(f"HNetStageConfig.max_chunks must be >= 1, got {self.max_chunks}")
        if self.lr_multiplier <= 0.0:
            raise ValueError(f"HNetStageConfig.lr_multiplier must be > 0, got {self.lr_multiplier}")
        if self.ratio_loss_weight < 0.0:
            raise ValueError(f"HNetStageConfig.ratio_loss_weight must be >= 0, got {self.ratio_loss_weight}")
        if self.residual_proj_init not in _VALID_RESIDUAL_INITS:
            raise ValueError(
                f"HNetStageConfig.residual_proj_init must be in {_VALID_RESIDUAL_INITS}, "
                f"got {self.residual_proj_init!r}"
            )
        if self.residual_proj_dtype not in _VALID_RESIDUAL_DTYPES:
            raise ValueError(
                f"HNetStageConfig.residual_proj_dtype must be in {_VALID_RESIDUAL_DTYPES}, "
                f"got {self.residual_proj_dtype!r}"
            )

    def parameter_count(self) -> int:
        """Exact trainable parameter count of this stage (Enc + Router + Chunk + DeChunk + Dec)."""
        d = int(self.d_model)
        m2_p = self.mamba2.parameter_count()
        enc_p = int(self.num_encoder_layers) * m2_p
        enc_norm_p = d if self.add_encoder_final_norm else 0
        dec_p = int(self.num_decoder_layers) * m2_p
        router_p = 2 * d * d  # W_q, W_k
        pad_p = (int(self.d_next) - d) if (self.use_pad_dimension and int(self.d_next) > d) else 0
        dechunk_p = d * d + (d if self.use_dechunk_norm else 0)  # residual_proj (+ optional dechunk_norm)
        return enc_p + enc_norm_p + router_p + pad_p + dechunk_p + dec_p


@dataclass(frozen=True)
class HNetConfig:
    """Complete recursive 1-stage or 2-stage byte-level H-Net configuration."""

    name: str
    seq_len: int
    stages: tuple[HNetStageConfig, ...]
    main_net: HNetTransformerConfig
    main_lr_multiplier: float = 1.0
    vocab_size: int = 256
    tie_embeddings: bool = False
    dtype: str = "bfloat16"
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02
    ste_mode: str = "straight_through"
    checkpoint_main_layers: bool = False
    use_dynamic_doc_mask: bool = True
    extra: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("HNetConfig.name must be non-empty")
        if self.vocab_size != 256 and self.vocab_size <= 0:
            raise ValueError(f"HNetConfig.vocab_size must be > 0, got {self.vocab_size}")
        if self.seq_len <= 0:
            raise ValueError(f"HNetConfig.seq_len must be > 0, got {self.seq_len}")
        if len(self.stages) not in (1, 2):
            raise ValueError(f"HNetConfig supports 1-stage or 2-stage hierarchy, got {len(self.stages)}")
        if self.main_lr_multiplier <= 0.0:
            raise ValueError(f"HNetConfig.main_lr_multiplier must be > 0, got {self.main_lr_multiplier}")
        if self.ste_mode not in _VALID_STE_MODES:
            raise ValueError(f"HNetConfig.ste_mode must be in {_VALID_STE_MODES}, got {self.ste_mode!r}")

        prev_len = int(self.seq_len)
        for i, st in enumerate(self.stages):
            if st.stage_idx != i:
                raise ValueError(f"stages[{i}].stage_idx must be {i}, got {st.stage_idx}")
            if st.max_chunks > prev_len:
                raise ValueError(
                    f"stages[{i}].max_chunks ({st.max_chunks}) exceeds incoming sequence length ({prev_len})"
                )
            expected_d_next = self.stages[i + 1].d_model if (i + 1 < len(self.stages)) else self.main_net.d_model
            if st.d_next != expected_d_next:
                raise ValueError(
                    f"stages[{i}].d_next ({st.d_next}) != next stage d_model ({expected_d_next})"
                )
            prev_len = int(st.max_chunks)

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def d_model(self) -> tuple[int, ...]:
        return (*tuple(s.d_model for s in self.stages), self.main_net.d_model)

    @property
    def target_ratios(self) -> tuple[float, ...]:
        return tuple(s.target_ratio for s in self.stages)

    @property
    def lr_multipliers(self) -> tuple[float, ...]:
        return (*tuple(s.lr_multiplier for s in self.stages), self.main_lr_multiplier)

    @property
    def max_chunks(self) -> tuple[int, ...]:
        return tuple(s.max_chunks for s in self.stages)

    @property
    def main_seq_len(self) -> int:
        return int(self.stages[-1].max_chunks)

    @property
    def arch_layout(self) -> str:
        inner = f"T{self.main_net.num_layers}"
        for st in reversed(self.stages):
            seg = f"m{st.num_encoder_layers} - {inner} - m{st.num_decoder_layers}"
            inner = f"[{seg}]" if st.stage_idx > 0 else seg
        return inner

    def stage_seq_len(self, stage_idx: int) -> int:
        if stage_idx == 0:
            return int(self.seq_len)
        return int(self.stages[stage_idx - 1].max_chunks)

    def parameter_count(self) -> int:
        """Exact trainable parameter count across byte embedding, all stages, main net, and LM head."""
        d0 = int(self.stages[0].d_model)
        v = int(self.vocab_size)
        total = v * d0  # byte_embed
        for st in self.stages:
            total += st.parameter_count()
        total += self.main_net.parameter_count()
        total += d0  # final_norm
        if not self.tie_embeddings:
            total += v * d0  # lm_head
        return total

    def with_overrides(self, **kwargs: object) -> HNetConfig:
        """Return a copy of this config with selected top-level fields updated."""
        fields = {
            "name": self.name,
            "seq_len": self.seq_len,
            "stages": self.stages,
            "main_net": self.main_net,
            "main_lr_multiplier": self.main_lr_multiplier,
            "vocab_size": self.vocab_size,
            "tie_embeddings": self.tie_embeddings,
            "dtype": self.dtype,
            "rms_norm_eps": self.rms_norm_eps,
            "init_std": self.init_std,
            "ste_mode": self.ste_mode,
            "checkpoint_main_layers": self.checkpoint_main_layers,
            "use_dynamic_doc_mask": self.use_dynamic_doc_mask,
            "extra": dict(self.extra),
        }
        fields.update(kwargs)
        return HNetConfig(**fields)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Built-in H-Net Presets (CI, GPU Smoke, and 1B / 3B VRAM Plans)
# ---------------------------------------------------------------------------


def hnet1_tiny_ci(*, seq_len: int = 24, max_chunks: int = 12, dtype: str = "float32") -> HNetConfig:
    """Fast CPU-CI 1-stage H-Net (``m2 - T1 - m2``, raw UTF-8 bytes, ``target_ratio=6.0``)."""
    m2 = HNetMamba2Config(
        d_model=16,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=16,
        d_next=24,
        num_encoder_layers=2,
        num_decoder_layers=2,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        mamba2=m2,
    )
    main = HNetTransformerConfig(
        d_model=24,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        head_dim=12,
        intermediate_size=48,
    )
    return HNetConfig(
        name="hnet1_tiny_ci",
        seq_len=seq_len,
        stages=(st0,),
        main_net=main,
        main_lr_multiplier=1.0,
        vocab_size=256,
        dtype=dtype,
    )


def hnet2_tiny_ci(
    *,
    seq_len: int = 24,
    max_chunks_0: int = 14,
    max_chunks_1: int = 8,
    dtype: str = "float32",
) -> HNetConfig:
    """Fast CPU-CI 2-stage H-Net (``m2 - [m1 - T1 - m1] - m2``, ``target_ratios=[3.0, 3.0]``)."""
    m2_0 = HNetMamba2Config(
        d_model=16,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
    )
    m2_1 = HNetMamba2Config(
        d_model=20,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=10,
        ngroups=1,
        chunk_size=8,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=16,
        d_next=20,
        num_encoder_layers=2,
        num_decoder_layers=2,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        mamba2=m2_0,
    )
    st1 = HNetStageConfig(
        stage_idx=1,
        d_model=20,
        d_next=24,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        mamba2=m2_1,
    )
    main = HNetTransformerConfig(
        d_model=24,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        head_dim=12,
        intermediate_size=48,
    )
    return HNetConfig(
        name="hnet2_tiny_ci",
        seq_len=seq_len,
        stages=(st0, st1),
        main_net=main,
        main_lr_multiplier=0.9,
        vocab_size=256,
        dtype=dtype,
    )


def hnet1_gpu_smoke(*, seq_len: int = 128, max_chunks: int = 64, dtype: str = "bfloat16") -> HNetConfig:
    """Blackwell GPU-legal 1-stage H-Net (``m4 - T4 - m4``, ``d_model=[128, 256]``, ``nheads=8`` TMA-aligned)."""
    m2 = HNetMamba2Config(
        d_model=128,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        mamba2=m2,
    )
    main = HNetTransformerConfig(
        d_model=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
    )
    return HNetConfig(
        name="hnet1_gpu_smoke",
        seq_len=seq_len,
        stages=(st0,),
        main_net=main,
        main_lr_multiplier=1.0,
        vocab_size=256,
        dtype=dtype,
    )


def hnet2_gpu_smoke(
    *,
    seq_len: int = 128,
    max_chunks_0: int = 64,
    max_chunks_1: int = 32,
    dtype: str = "bfloat16",
) -> HNetConfig:
    """Blackwell GPU-legal 2-stage H-Net (``m4 - [m1 - T4 - m1] - m4``, ``d_model=[128, 256, 384]``, ``nheads=8``)."""
    m2_0 = HNetMamba2Config(
        d_model=128,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    m2_1 = HNetMamba2Config(
        d_model=256,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=32,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        mamba2=m2_0,
    )
    st1 = HNetStageConfig(
        stage_idx=1,
        d_model=256,
        d_next=384,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        mamba2=m2_1,
    )
    main = HNetTransformerConfig(
        d_model=384,
        num_layers=4,
        num_heads=6,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=768,
    )
    return HNetConfig(
        name="hnet2_gpu_smoke",
        seq_len=seq_len,
        stages=(st0, st1),
        main_net=main,
        main_lr_multiplier=0.9,
        vocab_size=256,
        dtype=dtype,
    )


def hnet1_1b_plan(*, seq_len: int = 4096, max_chunks: int = 1024, dtype: str = "bfloat16") -> HNetConfig:
    """1B-class 1-stage H-Net (``m4 - T22 - m4``, ``d_model=[1024, 2048]``, ``N=6``) for VRAM planning."""
    m2 = HNetMamba2Config(
        d_model=1024,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=1024,
        d_next=2048,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        mamba2=m2,
    )
    main = HNetTransformerConfig(
        d_model=2048,
        num_layers=22,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=5632,
    )
    return HNetConfig(
        name="hnet1_1b_plan",
        seq_len=seq_len,
        stages=(st0,),
        main_net=main,
        main_lr_multiplier=1.0,
        vocab_size=256,
        dtype=dtype,
        checkpoint_main_layers=True,
    )


def hnet2_3b_plan(
    *,
    seq_len: int = 4096,
    max_chunks_0: int = 1792,
    max_chunks_1: int = 768,
    dtype: str = "bfloat16",
) -> HNetConfig:
    """3B-class 2-stage H-Net (``m4 - [m1 - T28 - m1] - m4``, ``d_model=[1024, 1536, 3072]``, ``N=[3, 3]``)."""
    m2_0 = HNetMamba2Config(
        d_model=1024,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    m2_1 = HNetMamba2Config(
        d_model=1536,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=64,
    )
    st0 = HNetStageConfig(
        stage_idx=0,
        d_model=1024,
        d_next=1536,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.03,
        mamba2=m2_0,
    )
    st1 = HNetStageConfig(
        stage_idx=1,
        d_model=1536,
        d_next=3072,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.03,
        mamba2=m2_1,
    )
    main = HNetTransformerConfig(
        d_model=3072,
        num_layers=28,
        num_heads=24,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=8192,
    )
    return HNetConfig(
        name="hnet2_3b_plan",
        seq_len=seq_len,
        stages=(st0, st1),
        main_net=main,
        main_lr_multiplier=0.9,
        vocab_size=256,
        dtype=dtype,
        checkpoint_main_layers=True,
    )


PRESETS = {
    "hnet1_tiny_ci": hnet1_tiny_ci,
    "hnet2_tiny_ci": hnet2_tiny_ci,
    "hnet1_gpu_smoke": hnet1_gpu_smoke,
    "hnet2_gpu_smoke": hnet2_gpu_smoke,
    "hnet1_1b_plan": hnet1_1b_plan,
    "hnet2_3b_plan": hnet2_3b_plan,
}


def get_preset(name: str, **kwargs: object) -> HNetConfig:
    """Instantiate a named H-Net preset config."""
    key = str(name).strip().lower()
    if key not in PRESETS:
        raise KeyError(f"Unknown H-Net preset {name!r}; expected one of {sorted(PRESETS)}")
    return PRESETS[key](**kwargs)  # type: ignore[arg-type]
