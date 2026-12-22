# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch ``safetensors`` (``sleek.io``) config & weight mapper for ``ByteDance/Ouro-1.4B`` & ``Ouro-2.6B``.

ByteDance's Ouro / LoopLM models (Zhu et al., arXiv:2510.25741) use ``head_dim=128``,
``hidden_size=2048``, ``intermediate_size=5632``, ``num_attention_heads=16``,
``num_key_value_heads=16``, SwiGLU, RoPE, and ``total_ut_steps=4`` — mapping **directly**
onto Sleek's native ``head_dim=128`` Paged-KV & BF16 Split-K Blackwell kernels with zero padding!

Features:
  - ``OuroConfig``: parses HuggingFace ``OuroForCausalLM`` ``config.json`` and constructs
    exact presets for ``ByteDance/Ouro-1.4B``, ``ByteDance/Ouro-2.6B``, and a compact ``mini``
    offline CI preset.
  - Exact HuggingFace tensor-name mapping (``model.layers.{i}.{self_attn,mlp,input_layernorm,...}``,
    ``early_exit_gate.weight`` / ``early_exit_gate.bias`` or ``model.exit_gate.*``,
    ``model.embed_tokens.weight``, ``model.norm.weight``, ``lm_head.weight``).
  - Deterministic synthetic weight generator + ``save_synthetic_ouro_safetensors`` /
    ``load_ouro_safetensors`` built strictly on public ``sleek.io`` (``save``, ``read``,
    ``read_header``, ``load``) with zero PyTorch and zero pickle!
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from core_block import BlockWeightsNP, LoopedModelConfig, LoopedModelWeightsNP, make_random_model_weights
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "OURO_EXIT_GATE_WEIGHT_ALIASES",
    "OuroConfig",
    "expected_ouro_tensor_names",
    "generate_synthetic_ouro_weights",
    "load_ouro_safetensors_cpu",
    "load_ouro_safetensors_gpu",
    "map_hf_tensors_to_ouro_weights",
    "save_ouro_safetensors",
]

OURO_EXIT_GATE_WEIGHT_ALIASES: tuple[tuple[str, str], ...] = (
    ("early_exit_gate.weight", "early_exit_gate.bias"),
    ("model.early_exit_gate.weight", "model.early_exit_gate.bias"),
    ("exit_gate.weight", "exit_gate.bias"),
    ("model.exit_gate.weight", "model.exit_gate.bias"),
)


@dataclass(frozen=True)
class OuroConfig:
    """Validated ``OuroForCausalLM`` configuration (compatible with ``ByteDance/Ouro-1.4B`` & ``2.6B``)."""

    model_type: str = "ouro"
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 128
    vocab_size: int = 49152
    total_ut_steps: int = 4
    early_exit_threshold: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 65536
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or (self.hidden_size % 64) != 0:
            raise ValueError(f"OuroConfig: hidden_size must be positive and divisible by 64, got {self.hidden_size}")
        if self.head_dim not in (64, 128):
            raise ValueError(f"OuroConfig: head_dim must be 64 or 128 for native Sleek Paged-KV, got {self.head_dim}")
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"OuroConfig: num_attention_heads ({self.num_attention_heads}) * head_dim ({self.head_dim}) "
                f"!= hidden_size ({self.hidden_size})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("OuroConfig: num_attention_heads must be divisible by num_key_value_heads")
        if self.num_hidden_layers < 1 or self.total_ut_steps < 1:
            raise ValueError("OuroConfig: num_hidden_layers and total_ut_steps must be >= 1")
        if not math.isfinite(self.early_exit_threshold) or not (0.0 < self.early_exit_threshold <= 1.0):
            raise ValueError(
                f"OuroConfig: early_exit_threshold must be in (0, 1], got {self.early_exit_threshold}"
            )

    @property
    def effective_layers(self) -> int:
        """Total effective transformer depth ``num_hidden_layers * total_ut_steps``."""
        return self.num_hidden_layers * self.total_ut_steps

    @property
    def native_sleek_head_dim_compatible(self) -> bool:
        """True when ``head_dim`` fits Sleek's ``PagedKVCache`` natively with zero padding."""
        return self.head_dim in (64, 128)

    def to_looped_model_config(self, *, kv_mode: str = "shared_terminal", block_size: int = 16) -> LoopedModelConfig:
        """Convert to a unified ``LoopedModelConfig`` (Prelude=0, Core=L, Coda=0, no Huginn injection)."""
        return LoopedModelConfig(
            hidden_size=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            num_prelude_layers=0,
            num_core_layers=self.num_hidden_layers,
            num_coda_layers=0,
            default_steps=self.total_ut_steps,
            kv_mode=kv_mode,
            kv_lora_rank=512 if self.hidden_size >= 1024 else 128,
            qk_rope_head_dim=64 if self.head_dim == 128 else 32,
            block_size=block_size,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
            residual_scale=1.0,
            use_input_injection=False,
            vocab_size=self.vocab_size,
            early_exit_threshold=self.early_exit_threshold,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "architectures": ["OuroForCausalLM"],
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "total_ut_steps": self.total_ut_steps,
            "early_exit_threshold": self.early_exit_threshold,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "tie_word_embeddings": self.tie_word_embeddings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OuroConfig:
        hidden_size = int(data.get("hidden_size", 2048))
        num_heads = int(data.get("num_attention_heads", 16))
        head_dim = int(data.get("head_dim", hidden_size // num_heads))
        return cls(
            model_type=str(data.get("model_type", "ouro")),
            hidden_size=hidden_size,
            intermediate_size=int(data.get("intermediate_size", 5632)),
            num_hidden_layers=int(data.get("num_hidden_layers", 24)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data.get("num_key_value_heads", num_heads)),
            head_dim=head_dim,
            vocab_size=int(data.get("vocab_size", 49152)),
            total_ut_steps=int(data.get("total_ut_steps", 4)),
            early_exit_threshold=float(data.get("early_exit_threshold", 1.0)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 65536)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> OuroConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def ouro_1_4b(cls) -> OuroConfig:
        """Official ``ByteDance/Ouro-1.4B`` architecture (24 physical layers x 4 UT steps = 96 effective)."""
        return cls(
            hidden_size=2048,
            intermediate_size=5632,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=16,
            head_dim=128,
            vocab_size=49152,
            total_ut_steps=4,
            early_exit_threshold=1.0,
            tie_word_embeddings=True,
        )

    @classmethod
    def ouro_2_6b(cls) -> OuroConfig:
        """Official ``ByteDance/Ouro-2.6B`` / ``Ouro-2.6B-Thinking`` architecture (48 physical layers x 4 UT steps)."""
        return cls(
            hidden_size=2048,
            intermediate_size=5632,
            num_hidden_layers=48,
            num_attention_heads=16,
            num_key_value_heads=16,
            head_dim=128,
            vocab_size=49152,
            total_ut_steps=4,
            early_exit_threshold=1.0,
            tie_word_embeddings=False,
        )

    @classmethod
    def mini(cls, *, num_hidden_layers: int = 2, total_ut_steps: int = 4) -> OuroConfig:
        """Compact ``head_dim=128`` Ouro preset for fast offline CI & safetensors round-trip tests."""
        return cls(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=128,
            vocab_size=512,
            total_ut_steps=total_ut_steps,
            early_exit_threshold=0.85,
            tie_word_embeddings=True,
        )


def expected_ouro_tensor_names(cfg: OuroConfig) -> list[str]:
    """List canonical HuggingFace ``OuroForCausalLM`` tensor keys for ``cfg``."""
    names = ["model.embed_tokens.weight"]
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        names.extend(
            [
                f"{p}.input_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            ]
        )
    names.extend(["model.norm.weight", "early_exit_gate.weight", "early_exit_gate.bias"])
    if not cfg.tie_word_embeddings:
        names.append("lm_head.weight")
    return names


def generate_synthetic_ouro_weights(
    cfg: OuroConfig,
    *,
    seed: int = 2026,
    scale_mult: float = 0.25,
    b_exit_gate: float = -0.5,
) -> tuple[LoopedModelWeightsNP, dict[str, np.ndarray]]:
    """Generate deterministic synthetic Ouro weights + canonical HF safetensors dictionary."""
    lcfg = cfg.to_looped_model_config(kv_mode="shared_terminal")
    model_w = make_random_model_weights(
        lcfg,
        seed=seed,
        scale_mult=scale_mult,
        include_exit_gate=True,
        b_exit_gate=b_exit_gate,
    )
    rng = np.random.default_rng(seed + 17)
    embed = rng.normal(0.0, 1.0 / math.sqrt(float(cfg.hidden_size)), size=(cfg.vocab_size, cfg.hidden_size)).astype(
        np.float32
    )
    if cfg.tie_word_embeddings:
        model_w.w_lm_head = embed.copy()

    hf_map: dict[str, np.ndarray] = {"model.embed_tokens.weight": embed}
    for i, bw in enumerate(model_w.core):
        p = f"model.layers.{i}"
        assert bw.w_q is not None and bw.w_k is not None and bw.w_v is not None
        hf_map[f"{p}.input_layernorm.weight"] = bw.w_norm1
        hf_map[f"{p}.self_attn.q_proj.weight"] = bw.w_q
        hf_map[f"{p}.self_attn.k_proj.weight"] = bw.w_k
        hf_map[f"{p}.self_attn.v_proj.weight"] = bw.w_v
        hf_map[f"{p}.self_attn.o_proj.weight"] = bw.w_o
        hf_map[f"{p}.post_attention_layernorm.weight"] = bw.w_norm2
        hf_map[f"{p}.mlp.gate_proj.weight"] = bw.w_gate
        hf_map[f"{p}.mlp.up_proj.weight"] = bw.w_up
        hf_map[f"{p}.mlp.down_proj.weight"] = bw.w_down

    assert model_w.w_final_norm is not None and model_w.w_exit_gate is not None
    hf_map["model.norm.weight"] = model_w.w_final_norm
    hf_map["early_exit_gate.weight"] = model_w.w_exit_gate.reshape(1, cfg.hidden_size).astype(np.float32)
    hf_map["early_exit_gate.bias"] = np.array([model_w.b_exit_gate], dtype=np.float32)
    if not cfg.tie_word_embeddings and model_w.w_lm_head is not None:
        hf_map["lm_head.weight"] = model_w.w_lm_head

    return model_w, hf_map


def save_ouro_safetensors(
    out_dir: str | Path,
    cfg: OuroConfig,
    hf_tensors: dict[str, np.ndarray],
    *,
    filename: str = "model.safetensors",
) -> Path:
    """Save ``config.json`` and BF16/FP32 ``safetensors`` weights using public ``sleek.io.save`` (zero PyTorch)."""
    import sleek
    import sleek.io as sio

    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")

    sleek_tensors: dict[str, Any] = {}
    for name, arr in hf_tensors.items():
        if "exit_gate" in name:
            # Keep exit gate in FP32 for exact halting threshold precision
            sleek_tensors[name] = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        else:
            u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
            sleek_tensors[name] = sleek.from_numpy(u16).view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))

    st_path = dst_dir / filename
    sio.save(
        st_path,
        sleek_tensors,
        metadata={
            "format": "pt",
            "model_type": cfg.model_type,
            "total_ut_steps": str(cfg.total_ut_steps),
            "producer": "sleek-experiments/looped-transformer",
        },
    )
    return st_path


def _host_tensor_to_f32(t: Any) -> np.ndarray:
    import sleek

    if t.dtype.name == "bfloat16":
        return bf16_u16_to_f32(t.view(sleek.uint16).numpy())
    return np.asarray(t.numpy(), dtype=np.float32)


def map_hf_tensors_to_ouro_weights(
    cfg: OuroConfig,
    tensors_f32: dict[str, np.ndarray],
    *,
    kv_mode: str = "shared_terminal",
) -> LoopedModelWeightsNP:
    """Map HF-named ``OuroForCausalLM`` arrays into ``LoopedModelWeightsNP``."""
    lcfg = cfg.to_looped_model_config(kv_mode=kv_mode)
    core: list[BlockWeightsNP] = []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        core.append(
            BlockWeightsNP(
                w_norm1=tensors_f32[f"{p}.input_layernorm.weight"],
                w_norm2=tensors_f32[f"{p}.post_attention_layernorm.weight"],
                w_q=tensors_f32[f"{p}.self_attn.q_proj.weight"],
                w_k=tensors_f32[f"{p}.self_attn.k_proj.weight"],
                w_v=tensors_f32[f"{p}.self_attn.v_proj.weight"],
                w_o=tensors_f32[f"{p}.self_attn.o_proj.weight"],
                w_gate=tensors_f32[f"{p}.mlp.gate_proj.weight"],
                w_up=tensors_f32[f"{p}.mlp.up_proj.weight"],
                w_down=tensors_f32[f"{p}.mlp.down_proj.weight"],
            )
        )

    w_exit_gate = None
    b_exit_gate = 0.0
    for wk, bk in OURO_EXIT_GATE_WEIGHT_ALIASES:
        if wk in tensors_f32:
            w_exit_gate = tensors_f32[wk].reshape(cfg.hidden_size).astype(np.float32)
            if bk in tensors_f32:
                b_exit_gate = float(tensors_f32[bk].reshape(-1)[0])
            break

    w_final_norm = tensors_f32.get("model.norm.weight", np.ones((cfg.hidden_size,), dtype=np.float32))
    if "lm_head.weight" in tensors_f32:
        w_lm_head = tensors_f32["lm_head.weight"]
    else:
        w_lm_head = tensors_f32.get("model.embed_tokens.weight")

    return LoopedModelWeightsNP(
        config=lcfg,
        prelude=[],
        core=core,
        coda=[],
        w_adapt=None,
        w_exit_gate=w_exit_gate,
        b_exit_gate=b_exit_gate,
        w_final_norm=w_final_norm,
        w_lm_head=w_lm_head,
    )


def load_ouro_safetensors_cpu(
    model_dir: str | Path,
    *,
    kv_mode: str = "shared_terminal",
    strict_align: bool = False,
) -> tuple[OuroConfig, LoopedModelWeightsNP, dict[str, str]]:
    """Validate and load an Ouro safetensors checkpoint strictly on CPU via ``sleek.io.read`` (zero GPU)."""
    import sleek.io as sio

    root = Path(model_dir)
    cfg = OuroConfig.from_json(root / "config.json")
    st_files = sorted(root.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {root}")

    merged_f32: dict[str, np.ndarray] = {}
    meta: dict[str, str] = {}
    for sf in st_files:
        _entries, fmeta, _start = sio.read_header(sf, strict_align=strict_align)
        meta.update(fmeta)
        flat = sio.read(sf, strict_align=strict_align)
        for name in flat.names:
            merged_f32[name] = _host_tensor_to_f32(flat.array(name))

    weights = map_hf_tensors_to_ouro_weights(cfg, merged_f32, kv_mode=kv_mode)
    return cfg, weights, meta


def load_ouro_safetensors_gpu(
    model_dir: str | Path,
    *,
    kv_mode: str = "shared_terminal",
    max_seq_len: int = 2048,
    pack_core_arena: bool = True,
    target: str | None = None,
) -> tuple[OuroConfig, Any]:
    """Load an Ouro safetensors checkpoint directly into a zero-PyTorch ``LoopedModel`` on CUDA."""
    from core_block import LoopedModel

    cfg, weights_np, _meta = load_ouro_safetensors_cpu(model_dir, kv_mode=kv_mode, strict_align=False)
    model = LoopedModel.from_numpy(
        weights_np,
        max_seq_len=max_seq_len,
        pack_core_arena=pack_core_arena,
        target=target,
    )
    return cfg, model
