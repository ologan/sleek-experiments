#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Export a reproducible corpus of Sleek's pure-PTX Blackwell/Rubin kernels.

Exports Sleek's emitted pure-PTX kernels across ``sm_100f``, ``sm_103f``, ``sm_120a``, and
``sm_107f`` from:

* ``sleek.mla``
* ``sleek.ssm``
* ``sleek.splitk``
* ``sleek.blockwise_fp8``
* ``sleek.tma_reduce``
* ``sleek.paged_kv``
* ``sleek.quant``
* ``sleek.fp8_attn_tcgen05_ptx``
* ``sleek.fp8_attn_sm12x_ptx``

Outputs a normalized ``manifest.json`` + ``ptx/<target>/<kernel_id>.ptx`` bundle containing
SHA-256 fingerprints, ``sleek-ptx`` structural hashes (``raw``, ``norm``, ``bag``), launch
metadata (grid/block/cluster/smem/tmem), and OASIS SARIF 2.1.0 verdicts.

Zero-PyTorch core (``SLEEK_DSL_BLOCK=torch`` clean): uses only Python stdlib + public
``sleek`` and ``sleek_ptx`` APIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sleek.blockwise_fp8
import sleek.mla
import sleek.paged_kv
import sleek.quant
import sleek.splitk
import sleek.ssm
import sleek.tma_reduce
import sleek_ptx

import sleek

DEFAULT_TARGETS: tuple[str, ...] = ("sm_100f", "sm_103f", "sm_120a", "sm_107f")
TCGEN05_TARGETS: frozenset[str] = frozenset({"sm_100f", "sm_100a", "sm_103f", "sm_103a", "sm_107f", "sm_107a"})

_PTX_VERSION_RE = re.compile(r"^\s*\.version\s+([0-9]+\.[0-9]+)", re.M)
_PTX_TARGET_RE = re.compile(r"^\s*\.target\s+([A-Za-z0-9_]+)", re.M)
_ENTRY_RE = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$.]+)", re.M)
_NTID_RE = re.compile(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
_SHARED_DECL_RE = re.compile(
    r"^\s*(?:\.extern\s+)?\.shared\b(?:\s+\.align\s+\d+)?\s+\.([a-z0-9]+)\s+[A-Za-z0-9_$.]+\s*\[\s*(\d*)\s*\]\s*;",
    re.M,
)
_PTX_TYPE_BYTES: dict[str, int] = {
    "b8": 1,
    "u8": 1,
    "s8": 1,
    "b16": 2,
    "u16": 2,
    "s16": 2,
    "f16": 2,
    "bf16": 2,
    "b32": 4,
    "u32": 4,
    "s32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
    "s64": 8,
    "f64": 8,
    "v2": 8,
    "v4": 16,
}


@dataclass(frozen=True)
class CorpusKernelSpec:
    """Metadata and pure-PTX emitter callback for one corpus kernel."""

    kernel_id: str
    family: str
    source_api: str
    emit_ptx: Callable[[str], str]
    block: tuple[int, int, int]
    grid: tuple[int, int, int]
    cluster: tuple[int, int, int] = (1, 1, 1)
    dynamic_smem_bytes: int = 0
    tmem_cols: int = 0
    warp_specialized: bool = False
    requires_tcgen05: bool = False
    description: str = ""


def _fp8_attn_tcgen05_smem_bytes(*, head_dim: int = 128, kv_stages: int = 4, bf16_diagonal_band: bool = False) -> int:
    """Compute dynamic SMEM bytes for ``sleek.fp8_attn_tcgen05_ptx`` (mirrors Sleek's documented layout)."""
    # Q (128xD E4M3) + kv_stages * (K 128xD + V 128xD E4M3) + optional BF16 diagonal staging + mbarriers
    # Verified directly against Sleek's sm10x FP8 attention emitter (148480 B standard, 182272 B bf16_diagonal_band).
    if head_dim == 128 and kv_stages == 4:
        return 182272 if bf16_diagonal_band else 148480
    q_bytes = 128 * head_dim
    kv_bytes = kv_stages * 2 * 128 * head_dim
    diag_bytes = (128 * head_dim * 2 + 1024) if bf16_diagonal_band else 0
    return q_bytes + kv_bytes + diag_bytes + 1024


def corpus_specs() -> tuple[CorpusKernelSpec, ...]:
    """Return the canonical list of Sleek pure-PTX kernel specifications across all 9 source families."""
    tc5_dense_smem = int(sleek.blockwise_fp8.tcgen05_blockwise_fp8_smem_bytes(grouped=False))
    tc5_grouped_smem = int(sleek.blockwise_fp8.tcgen05_blockwise_fp8_smem_bytes(grouped=True))

    return (
        # 1. sleek.mla
        CorpusKernelSpec(
            kernel_id="mla_write_latent_dl512_dr64_bs64",
            family="sleek.mla",
            source_api="sleek.mla.mla_write_latent_ptx",
            emit_ptx=lambda t: sleek.mla.mla_write_latent_ptx(t, d_latent=512, d_rope=64, block_size=64),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="MLA paged KV latent+RoPE writer (d_latent=512, d_rope=64, block_size=64)",
        ),
        CorpusKernelSpec(
            kernel_id="mla_paged_decode_dl512_dr64_bs64",
            family="sleek.mla",
            source_api="sleek.mla.mla_paged_decode_ptx",
            emit_ptx=lambda t: sleek.mla.mla_paged_decode_ptx(t, d_latent=512, d_rope=64, block_size=64),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="MLA paged decode attention over compressed latent cache",
        ),
        # 2. sleek.ssm (Mamba-2 SSD forward + backward)
        CorpusKernelSpec(
            kernel_id="ssm_ssd_chunk_cumsum_q64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_chunk_cumsum_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_chunk_cumsum_ptx(t, chunk_size=64),
            block=(64, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD chunk cumsum forward",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_chunk_state_q64_p64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_chunk_state_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_chunk_state_ptx(t, chunk_size=64, headdim=64, dstate=64),
            block=(128, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD chunk state reduction forward",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_state_passing",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_state_passing_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_state_passing_ptx(t),
            block=(128, 1, 1),
            grid=(8, 1, 1),
            description="Mamba-2 SSD inter-chunk state passing forward",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_chunk_cb_q64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_chunk_cb_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_chunk_cb_ptx(t, chunk_size=64, dstate=64),
            block=(128, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD intra-chunk CB Gram matrix forward",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_chunk_scan_output_q64_p64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_chunk_scan_output_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_chunk_scan_output_ptx(t, chunk_size=64, headdim=64, dstate=64),
            block=(128, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD chunk scan output forward",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_step_p64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_step_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_step_ptx(t, headdim=64, dstate=64),
            block=(256, 1, 1),
            grid=(8, 1, 1),
            description="Mamba-2 SSD single-token recurrent decode step",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_bwd_dh_local_q64_p64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_bwd_dh_local_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_bwd_dh_local_ptx(t, chunk_size=64, headdim=64, dstate=64),
            block=(128, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD backward local dH",
        ),
        CorpusKernelSpec(
            kernel_id="ssm_ssd_bwd_dx_q64_p64_n64",
            family="sleek.ssm",
            source_api="sleek.ssm.ssd_bwd_dx_ptx",
            emit_ptx=lambda t: sleek.ssm.ssd_bwd_dx_ptx(t, chunk_size=64, headdim=64, dstate=64),
            block=(128, 1, 1),
            grid=(8, 4, 1),
            description="Mamba-2 SSD backward dX",
        ),
        # 3. sleek.splitk
        CorpusKernelSpec(
            kernel_id="splitk_bf16_gemm_m16",
            family="sleek.splitk",
            source_api="sleek.splitk.splitk_bf16_gemm_ptx",
            emit_ptx=lambda t: sleek.splitk.splitk_bf16_gemm_ptx(t, tile_m=16, epilogue="partials_f32"),
            block=(128, 1, 1),
            grid=(16, 4, 1),
            description="Split-K BF16 GEMM (cp.async 2-stage pipeline, FP32 partials)",
        ),
        CorpusKernelSpec(
            kernel_id="splitk_fp8_blockwise_gemm_m16",
            family="sleek.splitk",
            source_api="sleek.splitk.splitk_fp8_blockwise_gemm_ptx",
            emit_ptx=lambda t: sleek.splitk.splitk_fp8_blockwise_gemm_ptx(t, tile_m=16, epilogue="partials_f32"),
            block=(128, 1, 1),
            grid=(16, 4, 1),
            description="Split-K blockwise FP8 GEMM (cp.async 2-stage pipeline, FP32 partials)",
        ),
        CorpusKernelSpec(
            kernel_id="splitk_reduce_bf16",
            family="sleek.splitk",
            source_api="sleek.splitk.splitk_reduce_ptx",
            emit_ptx=lambda t: sleek.splitk.splitk_reduce_ptx(t, out_dtype="bfloat16"),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="Split-K deterministic FP32 partial reducer to BF16",
        ),
        CorpusKernelSpec(
            kernel_id="splitk_f32_to_bf16",
            family="sleek.splitk",
            source_api="sleek.splitk.f32_to_bf16_ptx",
            emit_ptx=lambda t: sleek.splitk.f32_to_bf16_ptx(t),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="Split-K FP32-to-BF16 cast helper",
        ),
        # 4. sleek.blockwise_fp8
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_quant_1x128",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.quantize_fp8_1x128_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.quantize_fp8_1x128_ptx(t, in_dtype="bfloat16"),
            block=(32, 1, 1),
            grid=(64, 1, 1),
            description="DeepSeek-V3 style 1x128 activation FP8 E4M3 quantization",
        ),
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_quant_128x128",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.quantize_fp8_128x128_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.quantize_fp8_128x128_ptx(t, in_dtype="bfloat16"),
            block=(256, 1, 1),
            grid=(16, 16, 1),
            description="DeepSeek-V3 style 128x128 weight FP8 E4M3 quantization",
        ),
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_gemm_dense_bf16",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.fp8_blockwise_gemm_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.fp8_blockwise_gemm_ptx(t, out_dtype="bfloat16", grouped=False),
            block=(256, 1, 1),
            grid=(16, 16, 1),
            description="Portable Blackwell blockwise FP8 dense GEMM (cp.async + MMA)",
        ),
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_gemm_grouped_bf16",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.fp8_blockwise_gemm_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.fp8_blockwise_gemm_ptx(t, out_dtype="bfloat16", grouped=True),
            block=(256, 1, 1),
            grid=(16, 16, 1),
            description="Portable Blackwell blockwise FP8 ragged MoE grouped GEMM",
        ),
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_tcgen05_dense_bf16",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.fp8_blockwise_tcgen05_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.fp8_blockwise_tcgen05_ptx(t, out_dtype="bfloat16", grouped=False),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            cluster=(2, 1, 1),
            dynamic_smem_bytes=tc5_dense_smem,
            tmem_cols=512,
            warp_specialized=True,
            requires_tcgen05=True,
            description="Datacenter Blackwell 2-CTA warp-specialized tcgen05 blockwise FP8 dense GEMM",
        ),
        CorpusKernelSpec(
            kernel_id="blockwise_fp8_tcgen05_grouped_bf16",
            family="sleek.blockwise_fp8",
            source_api="sleek.blockwise_fp8.fp8_blockwise_tcgen05_ptx",
            emit_ptx=lambda t: sleek.blockwise_fp8.fp8_blockwise_tcgen05_ptx(t, out_dtype="bfloat16", grouped=True),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            cluster=(2, 1, 1),
            dynamic_smem_bytes=tc5_grouped_smem,
            tmem_cols=512,
            warp_specialized=True,
            requires_tcgen05=True,
            description="Datacenter Blackwell 2-CTA warp-specialized tcgen05 blockwise FP8 grouped MoE GEMM",
        ),
        # 5. sleek.tma_reduce
        CorpusKernelSpec(
            kernel_id="tma_reduce_1d_f32_tn1024",
            family="sleek.tma_reduce",
            source_api="sleek.tma_reduce.tma_reduce_1d_ptx",
            emit_ptx=lambda t: sleek.tma_reduce.tma_reduce_1d_ptx(t, tile_n=1024, indexed=False, noftz=True),
            block=(256, 1, 1),
            grid=(32, 1, 1),
            description="1-D TMA cp.reduce.async.bulk.add.noftz.f32 reduction",
        ),
        CorpusKernelSpec(
            kernel_id="tma_reduce_2d_f32_bm8_bn128",
            family="sleek.tma_reduce",
            source_api="sleek.tma_reduce.tma_reduce_2d_ptx",
            emit_ptx=lambda t: sleek.tma_reduce.tma_reduce_2d_ptx(t, box_m=8, box_n=128),
            block=(256, 1, 1),
            grid=(16, 4, 1),
            description="2-D tensor-map TMA cp.reduce.async.bulk.tensor.2d reduction",
        ),
        CorpusKernelSpec(
            kernel_id="tma_reduce_atomic_baseline",
            family="sleek.tma_reduce",
            source_api="sleek.tma_reduce.atomic_reduce_baseline_ptx",
            emit_ptx=lambda t: sleek.tma_reduce.atomic_reduce_baseline_ptx(t, indexed=False),
            block=(256, 1, 1),
            grid=(32, 1, 1),
            description="Reference global atomic reduction baseline",
        ),
        # 6. sleek.paged_kv
        CorpusKernelSpec(
            kernel_id="paged_kv_write_d128_bs64",
            family="sleek.paged_kv",
            source_api="sleek.paged_kv.paged_kv_write_ptx",
            emit_ptx=lambda t: sleek.paged_kv.paged_kv_write_ptx(t, head_dim=128, block_size=64),
            block=(128, 1, 1),
            grid=(16, 1, 1),
            description="Paged KV cache append kernel (head_dim=128, block_size=64)",
        ),
        CorpusKernelSpec(
            kernel_id="paged_kv_rope_write_d128_bs64",
            family="sleek.paged_kv",
            source_api="sleek.paged_kv.rope_and_write_paged_kv_ptx",
            emit_ptx=lambda t: sleek.paged_kv.rope_and_write_paged_kv_ptx(t, head_dim=128, block_size=64),
            block=(128, 1, 1),
            grid=(16, 1, 1),
            description="Fused RoPE + paged KV cache write kernel",
        ),
        CorpusKernelSpec(
            kernel_id="paged_kv_decode_d128_bs64",
            family="sleek.paged_kv",
            source_api="sleek.paged_kv.paged_kv_decode_ptx",
            emit_ptx=lambda t: sleek.paged_kv.paged_kv_decode_ptx(t, head_dim=128, block_size=64),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="Paged KV decode attention kernel",
        ),
        CorpusKernelSpec(
            kernel_id="paged_kv_prefill_d128_bs64",
            family="sleek.paged_kv",
            source_api="sleek.paged_kv.paged_kv_prefill_ptx",
            emit_ptx=lambda t: sleek.paged_kv.paged_kv_prefill_ptx(t, head_dim=128, block_size=64),
            block=(256, 1, 1),
            grid=(16, 1, 1),
            description="Paged KV prefill attention kernel",
        ),
        # 7. sleek.quant
        CorpusKernelSpec(
            kernel_id="quant_w4a16_linear_nf4_g64",
            family="sleek.quant",
            source_api="sleek.quant.w4a16_linear_ptx",
            emit_ptx=lambda t: sleek.quant.w4a16_linear_ptx(t, group_size=64, fmt="nf4", scale_dtype="bfloat16"),
            block=(128, 1, 1),
            grid=(32, 1, 1),
            description="W4A16 NF4 group-64 fused dequant+GEMV linear kernel",
        ),
        CorpusKernelSpec(
            kernel_id="quant_w4a16_linear_nvfp4_g64",
            family="sleek.quant",
            source_api="sleek.quant.w4a16_linear_ptx",
            emit_ptx=lambda t: sleek.quant.w4a16_linear_ptx(t, group_size=64, fmt="nvfp4", scale_dtype="bfloat16"),
            block=(128, 1, 1),
            grid=(32, 1, 1),
            description="W4A16 NVFP4 group-64 fused dequant+GEMV linear kernel",
        ),
        # 8. sleek.fp8_attn_tcgen05_ptx
        CorpusKernelSpec(
            kernel_id="fp8_attn_tcgen05_causal_d128",
            family="sleek.fp8_attn_tcgen05_ptx",
            source_api="sleek.fp8_attn_tcgen05_ptx",
            emit_ptx=lambda t: sleek.fp8_attn_tcgen05_ptx(t, head_dim=128, causal=True, kv_stages=4),
            block=(192, 1, 1),
            grid=(16, 8, 1),
            cluster=(1, 1, 1),
            dynamic_smem_bytes=_fp8_attn_tcgen05_smem_bytes(head_dim=128, kv_stages=4, bf16_diagonal_band=False),
            tmem_cols=256,
            warp_specialized=True,
            requires_tcgen05=True,
            description="Datacenter Blackwell warp-specialized tcgen05 FP8 E4M3 causal FlashAttention",
        ),
        CorpusKernelSpec(
            kernel_id="fp8_attn_tcgen05_causal_d128_bf16diag",
            family="sleek.fp8_attn_tcgen05_ptx",
            source_api="sleek.fp8_attn_tcgen05_ptx",
            emit_ptx=lambda t: sleek.fp8_attn_tcgen05_ptx(
                t, head_dim=128, causal=True, kv_stages=4, bf16_diagonal_band=True
            ),
            block=(192, 1, 1),
            grid=(16, 8, 1),
            cluster=(1, 1, 1),
            dynamic_smem_bytes=_fp8_attn_tcgen05_smem_bytes(head_dim=128, kv_stages=4, bf16_diagonal_band=True),
            tmem_cols=256,
            warp_specialized=True,
            requires_tcgen05=True,
            description="Datacenter Blackwell tcgen05 FP8 causal FlashAttention with BF16 diagonal band",
        ),
        # 9. sleek.fp8_attn_sm12x_ptx
        CorpusKernelSpec(
            kernel_id="fp8_attn_sm12x_causal_d128",
            family="sleek.fp8_attn_sm12x_ptx",
            source_api="sleek.fp8_attn_sm12x_ptx",
            emit_ptx=lambda t: sleek.fp8_attn_sm12x_ptx(t, head_dim=128, causal=True),
            block=(128, 1, 1),
            grid=(16, 8, 1),
            description="Portable sm_120a/sm_100f FP8 E4M3 causal FlashAttention (cp.async + MMA)",
        ),
        CorpusKernelSpec(
            kernel_id="fp8_attn_sm12x_causal_d128_bf16diag",
            family="sleek.fp8_attn_sm12x_ptx",
            source_api="sleek.fp8_attn_sm12x_ptx",
            emit_ptx=lambda t: sleek.fp8_attn_sm12x_ptx(t, head_dim=128, causal=True, bf16_diagonal_band=True),
            block=(128, 1, 1),
            grid=(16, 8, 1),
            description="Portable sm_120a/sm_100f FP8 causal FlashAttention with BF16 diagonal band",
        ),
    )


def _normalize_ptx(ptx: str) -> str:
    """Normalize line endings so SHA-256 hashes are byte-reproducible across environments."""
    text = ptx.replace("\r\n", "\n").replace("\r", "\n")
    return text if text.endswith("\n") else text + "\n"


def _parse_static_smem_bytes(ptx: str) -> int:
    """Sum static ``.shared`` array declaration byte sizes from PTX."""
    total = 0
    for dtype, count_s in _SHARED_DECL_RE.findall(ptx):
        if not count_s:
            continue
        elem_size = _PTX_TYPE_BYTES.get(dtype.lower(), 1)
        total += elem_size * int(count_s)
    return total


def _parse_launch_metadata(spec: CorpusKernelSpec, ptx: str) -> dict[str, Any]:
    """Build normalized launch metadata combining PTX directives and kernel launch config."""
    m_ntid = _NTID_RE.search(ptx)
    if m_ntid:
        bx = int(m_ntid.group(1))
        by = int(m_ntid.group(2)) if m_ntid.group(2) else 1
        bz = int(m_ntid.group(3)) if m_ntid.group(3) else 1
        block = [bx, by, bz]
    else:
        block = list(spec.block)

    static_smem = _parse_static_smem_bytes(ptx)
    dynamic_smem = int(spec.dynamic_smem_bytes)
    cta_group = 2 if "cta_group::2" in ptx else 1
    cluster = list(spec.cluster)
    if cta_group == 2 and cluster == [1, 1, 1]:
        cluster = [2, 1, 1]

    return {
        "grid": list(spec.grid),
        "block": block,
        "threads_per_cta": block[0] * block[1] * block[2],
        "cluster": cluster,
        "cta_group": cta_group,
        "static_smem_bytes": static_smem,
        "dynamic_smem_bytes": dynamic_smem,
        "total_smem_bytes": static_smem + dynamic_smem,
        "tmem_cols": int(spec.tmem_cols),
        "warp_specialized": bool(spec.warp_specialized),
        "uses_tcgen05": "tcgen05." in ptx,
        "uses_tma": ("cp.async.bulk" in ptx) or ("cp.reduce.async.bulk" in ptx),
        "uses_cp_async": bool(re.search(r"\bcp\.async\.(?:ca|cg)\b", ptx)),
    }


def _fingerprint_ptx_text(ptx_text: str) -> dict[str, Any]:
    """Run ``sleek_ptx.fingerprint`` on PTX text via a temporary file."""
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", encoding="utf-8", delete=True) as tmp:
        tmp.write(ptx_text)
        tmp.flush()
        fp = sleek_ptx.fingerprint(tmp.name)
    entries = {k: v for k, v in fp.items() if v.get("kind") == "entry"}
    if not entries:
        return {"entry_names": [], "hash_raw": None, "hash_norm": None, "hash_bag": None, "total_instructions": 0}
    sorted_names = sorted(entries.keys())
    if len(sorted_names) == 1:
        rec = entries[sorted_names[0]]
        return {
            "entry_names": sorted_names,
            "hash_raw": rec["hash_raw"],
            "hash_norm": rec["hash_norm"],
            "hash_bag": rec["hash_bag"],
            "total_instructions": int(rec["total"]),
            "classes": dict(sorted(rec["classes"].items())),
            "mbarrier_ops": dict(sorted(rec["mbarrier_ops"].items())),
        }
    norm = hashlib.sha256("\n".join(sorted(entries[n]["hash_norm"] for n in sorted_names)).encode()).hexdigest()[:16]
    bag = hashlib.sha256("\n".join(sorted(entries[n]["hash_bag"] for n in sorted_names)).encode()).hexdigest()[:16]
    raw = hashlib.sha256("\n".join(sorted(entries[n]["hash_raw"] for n in sorted_names)).encode()).hexdigest()[:16]
    return {
        "entry_names": sorted_names,
        "hash_raw": raw,
        "hash_norm": norm,
        "hash_bag": bag,
        "total_instructions": sum(int(entries[n]["total"]) for n in sorted_names),
    }


def export_sleek_corpus(
    out_dir: str | Path,
    *,
    targets: Sequence[str] = DEFAULT_TARGETS,
    specs: Sequence[CorpusKernelSpec] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Export Sleek's pure-PTX corpus, manifest JSON, and OASIS SARIF 2.1.0 verdict log.

    Parameters
    ----------
    out_dir:
        Destination directory where ``ptx/<target>/<kernel_id>.ptx``, ``manifest.json``, and
        ``sleek_corpus.sarif.json`` will be written.
    targets:
        PTX target architectures to emit (defaults to ``sm_100f``, ``sm_103f``, ``sm_120a``, ``sm_107f``).
    specs:
        Optional custom kernel specifications (defaults to :func:`corpus_specs`).
    strict:
        If ``True``, treat ``sleek-ptx`` advice diagnostics as errors when computing verdicts.
    """
    root = Path(out_dir).resolve()
    ptx_root = root / "ptx"
    ptx_root.mkdir(parents=True, exist_ok=True)

    selected_specs = tuple(specs) if specs is not None else corpus_specs()
    target_list = tuple(str(t) for t in targets)
    all_rules = sleek_ptx.list_rules()

    records: list[dict[str, Any]] = []
    skipped_records: list[dict[str, Any]] = []
    all_sarif_findings: list[dict[str, Any]] = []

    for spec in selected_specs:
        for target in target_list:
            if spec.requires_tcgen05 and target not in TCGEN05_TARGETS:
                # Confirm Sleek's own emitter cleanly refuses non-tcgen05 targets such as sm_120a.
                refusal_msg = f"tcgen05/TMEM unsupported on target {target}"
                try:
                    spec.emit_ptx(target)
                except Exception as exc:
                    refusal_msg = f"{type(exc).__name__}: {exc}"
                skipped_records.append({
                    "kernel_id": spec.kernel_id,
                    "family": spec.family,
                    "source_api": spec.source_api,
                    "target": target,
                    "status": "target_unsupported",
                    "reason": refusal_msg,
                })
                continue

            ptx_text = _normalize_ptx(spec.emit_ptx(target))
            rel_path = Path("ptx") / target / f"{spec.kernel_id}.ptx"
            abs_path = root / rel_path
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_text(ptx_text, encoding="utf-8")

            sha256_hex = hashlib.sha256(ptx_text.encode("utf-8")).hexdigest()
            ptx_ver_m = _PTX_VERSION_RE.search(ptx_text)
            ptx_tgt_m = _PTX_TARGET_RE.search(ptx_text)
            entries = _ENTRY_RE.findall(ptx_text)

            t0 = time.perf_counter()
            reps = sleek_ptx.lint_text(ptx_text)
            diags = sleek_ptx.diagnostics(
                reps,
                require_pdl_entry_wait=False,
                strict=strict,
                source_file=rel_path.as_posix(),
                include_pdl_active=True,
            )
            verdict_default = sleek_ptx.verdict(reps, strict=False, include_pdl_active=True)
            verdict_strict = sleek_ptx.verdict(reps, strict=True, include_pdl_active=True)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            all_sarif_findings.extend(diags)
            fp_info = _fingerprint_ptx_text(ptx_text)
            launch_meta = _parse_launch_metadata(spec, ptx_text)

            error_count = sum(1 for d in diags if d["severity"] == "error")
            advice_count = sum(1 for d in diags if d["severity"] != "error")

            records.append({
                "kernel_id": spec.kernel_id,
                "family": spec.family,
                "source_api": spec.source_api,
                "description": spec.description,
                "target": target,
                "ptx_target_header": ptx_tgt_m.group(1) if ptx_tgt_m else target,
                "ptx_version": ptx_ver_m.group(1) if ptx_ver_m else "unknown",
                "entry_name": entries[0] if entries else spec.kernel_id,
                "ptx_relpath": rel_path.as_posix(),
                "ptx_bytes": len(ptx_text.encode("utf-8")),
                "sha256": sha256_hex,
                "fingerprint": fp_info,
                "launch_metadata": launch_meta,
                "sleek_ptx": {
                    "version": sleek_ptx.__version__,
                    "rules_available": len(all_rules),
                    "verdict": verdict_default,
                    "strict_verdict": verdict_strict,
                    "errors": error_count,
                    "advice": advice_count,
                    "elapsed_ms": elapsed_ms,
                    "diagnostics": diags,
                },
            })

    # Deterministic corpus digest computed solely over sorted (target, kernel_id, sha256).
    corpus_hash_input = "\n".join(
        f"{r['target']}:{r['kernel_id']}:{r['sha256']}"
        for r in sorted(records, key=lambda x: (x["target"], x["kernel_id"]))
    )
    corpus_sha256 = hashlib.sha256(corpus_hash_input.encode("utf-8")).hexdigest()

    sarif_log = sleek_ptx.to_sarif(
        all_sarif_findings,
        tool_version=sleek_ptx.__version__,
        rules=all_rules,
    )
    sarif_path = root / "sleek_corpus.sarif.json"
    sarif_path.write_text(json.dumps(sarif_log, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary_by_target: dict[str, dict[str, int]] = {}
    for target in target_list:
        t_recs = [r for r in records if r["target"] == target]
        summary_by_target[target] = {
            "exported": len(t_recs),
            "target_unsupported": sum(1 for s in skipped_records if s["target"] == target),
            "pass": sum(1 for r in t_recs if r["sleek_ptx"]["verdict"] == "pass"),
            "vacuous": sum(1 for r in t_recs if r["sleek_ptx"]["verdict"] == "vacuous"),
            "fail": sum(1 for r in t_recs if r["sleek_ptx"]["verdict"] == "fail"),
            "strict_fail": sum(1 for r in t_recs if r["sleek_ptx"]["strict_verdict"] == "fail"),
            "errors": sum(r["sleek_ptx"]["errors"] for r in t_recs),
            "advice": sum(r["sleek_ptx"]["advice"] for r in t_recs),
        }

    manifest: dict[str, Any] = {
        "schema": 1,
        "tool": "ptx-verifier-crosscheck.export_sleek_corpus",
        "sleek_version": getattr(sleek, "__version__", "unknown"),
        "sleek_ptx_version": sleek_ptx.__version__,
        "sleek_ptx_rule_count": len(all_rules),
        "targets": list(target_list),
        "families": sorted({s.family for s in selected_specs}),
        "corpus_sha256": corpus_sha256,
        "sarif_relpath": sarif_path.name,
        "summary": {
            "total_exported": len(records),
            "total_target_unsupported": len(skipped_records),
            "total_pass": sum(1 for r in records if r["sleek_ptx"]["verdict"] == "pass"),
            "total_vacuous": sum(1 for r in records if r["sleek_ptx"]["verdict"] == "vacuous"),
            "total_fail": sum(1 for r in records if r["sleek_ptx"]["verdict"] == "fail"),
            "total_strict_fail": sum(1 for r in records if r["sleek_ptx"]["strict_verdict"] == "fail"),
            "total_errors": sum(r["sleek_ptx"]["errors"] for r in records),
            "total_advice": sum(r["sleek_ptx"]["advice"] for r in records),
            "by_target": summary_by_target,
        },
        "kernels": records,
        "skipped": skipped_records,
    }

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="export_sleek_corpus",
        description="Export Sleek's pure-PTX Blackwell/Rubin corpus with SHA-256 fingerprints, "
        "launch metadata, and sleek-ptx SARIF 2.1.0 verdicts.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("corpus_out"),
        help="Destination directory for PTX bundle, manifest.json, and sleek_corpus.sarif.json",
    )
    p.add_argument(
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Target PTX architectures to export (default: sm_100f sm_103f sm_120a sm_107f)",
    )
    p.add_argument("--strict", action="store_true", help="Treat advice diagnostics as errors")
    p.add_argument("--json", action="store_true", help="Print manifest summary as JSON to stdout")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = export_sleek_corpus(args.out_dir, targets=args.targets, strict=args.strict)
    if args.json:
        print(json.dumps(manifest["summary"], indent=2, sort_keys=True))
    else:
        s = manifest["summary"]
        print(
            f"[export] exported={s['total_exported']} skipped={s['total_target_unsupported']} "
            f"pass={s['total_pass']} vacuous={s['total_vacuous']} fail={s['total_fail']} "
            f"strict_fail={s['total_strict_fail']} corpus_sha256={manifest['corpus_sha256'][:16]}"
        )
        print(f"[export] manifest: {Path(args.out_dir).resolve() / 'manifest.json'}")
        print(f"[export] sarif:    {Path(args.out_dir).resolve() / 'sleek_corpus.sarif.json'}")
    return 1 if manifest["summary"]["total_fail"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
