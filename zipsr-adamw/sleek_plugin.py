# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional Blackwell PTX backend adapter for ``zipsr_adamw.kernels.plugin_api``.

Conforms to the public ``ZipSRKernelBackend`` plugin protocol introduced on
``a2o-labs/zipsr-adamw`` ``main`` (``a8311db+`` / ``v0.2.8.0``), exposing:
  - ``step_single(...)`` — single-launch ``v4`` PTX kernel (``scalar_abi="plugin_0d"``),
    zero extra ATen ops, zero host syncs, ``torch.cuda.CUDAGraph``-capturable, PDL-enabled.
  - ``prepare_multi(...)`` / ``step_multi(...)`` — unified descriptor-table multi-tensor
    hook proposed for ``v0.2.8.0`` (``1`` single GPU launch for any ``N >= 1`` BF16 bucket,
    including ``N = 1`` so ``sm_100a``/``sm_100f`` hits the ``55r`` 9-CTA/SM fast path).

This module stays cleanly outside core ``ologan-sleek`` (which remains 100% PyTorch-free)
and has zero import-time dependency on ``zipsr_adamw`` or third-party kernel code.
"""
from __future__ import annotations

import importlib.util
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sleek.ptx import NativeKernel, resolve_target

WEIGHT_MODE_BF16_SR_NOECO = 1
EPILOGUE_NONE = 0

_LOCAL_MOD: Any | None = None


def _load_sleek_zipsr() -> Any:
    global _LOCAL_MOD
    if _LOCAL_MOD is not None:
        return _LOCAL_MOD
    mod_path = Path(__file__).resolve().parent / "zipsr_adamw.py"
    spec = importlib.util.spec_from_file_location("_sleek_zipsr_v4_impl", mod_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load local Sleek ZipSR module at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _LOCAL_MOD = mod
    return mod


@dataclass(frozen=True)
class SleekMultiTensorPlan:
    """Reusable GPU descriptor table for zero-overhead ``step_multi`` & CUDA Graph capture."""

    ptr_key: tuple[tuple[int, int, int, int, int, int, int, int], ...]
    desc_gpu: Any  # torch.Tensor[uint8] (64 B/tensor)
    ends_gpu: Any  # torch.Tensor[int32] (prefix-sum block ends)
    num_tensors: int
    total_blocks: int
    device: Any


class SleekZipSRBackend:
    """Blackwell PTX (``v4``: ``.f32x2`` + ``CREDUX`` + PDL) backend for ``ZipSRKernelBackend``."""

    name: str = "sleek"
    priority: int = 100

    # Checkpoint / conformance metadata (byte-exact with zipsr-adamw 0.2.7+ block-128 layout)
    block_size: int = 128
    nibble_order: str = "lo_even_hi_odd"
    v_scale_domain: str = "v"

    def __init__(
        self,
        *,
        target: str | None = None,
        use_hw_cvt_rs: bool | None = None,
        use_pdl: bool = True,
        allow_spill: bool = False,
    ) -> None:
        self._target_override = target
        self._resolved_target: str | None = None
        self.use_hw_cvt_rs = use_hw_cvt_rs
        self.use_pdl = bool(use_pdl)
        self.allow_spill = bool(allow_spill)
        self._single_cache: dict[tuple[Any, ...], NativeKernel] = {}
        self._mt_cache: dict[tuple[Any, ...], NativeKernel] = {}
        self._plan_cache: dict[tuple[Any, ...], SleekMultiTensorPlan] = {}

    def _eff_target(self) -> str:
        if self._resolved_target is None:
            prefer_arch = (self._target_override is None) and (self.use_hw_cvt_rs is not False)
            self._resolved_target = str(resolve_target(self._target_override, prefer_arch_specific=prefer_arch))
        return self._resolved_target

    def _get_single_kernel(self) -> NativeKernel:
        tgt = self._eff_target()
        key = (tgt, self.use_hw_cvt_rs, self.use_pdl)
        nk = self._single_cache.get(key)
        if nk is None:
            sz = _load_sleek_zipsr()
            kname, cubin, _, _ = sz.compile_zipsr_cubin(
                tgt,
                "bfloat16",
                "bfloat16",
                "zipsr",
                True,
                False,
                self.use_hw_cvt_rs,
                self.allow_spill,
                "v4",
                self.use_pdl,
                "plugin_0d",
            )
            nk = NativeKernel(cubin, kname)
            self._single_cache[key] = nk
        return nk

    def _get_mt_kernel(self) -> NativeKernel:
        tgt = self._eff_target()
        key = (tgt, self.use_hw_cvt_rs, self.use_pdl)
        nk = self._mt_cache.get(key)
        if nk is None:
            sz = _load_sleek_zipsr()
            kname, cubin, _, _ = sz.compile_zipsr_v4_mt_cubin(
                tgt,
                True,
                self.use_hw_cvt_rs,
                self.allow_spill,
                use_pdl=self.use_pdl,
                scalar_abi="plugin_0d",
            )
            nk = NativeKernel(cubin, kname)
            self._mt_cache[key] = nk
        return nk

    def supports(
        self,
        *,
        device: Any,
        cc: tuple[int, int] | None,
        weight_mode: int,
        epilogue: int,
        param_dtype: Any,
        grad_dtype: Any,
        m_codebook: str = "nf4",
        use_cautious: bool = False,
        m_nf4_sr: bool = False,
    ) -> bool:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
            return False
        if cc is None and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            cc = torch.cuda.get_device_capability(idx)
        if cc is None or cc[0] < 10:
            return False
        return (
            int(weight_mode) == WEIGHT_MODE_BF16_SR_NOECO
            and int(epilogue) == EPILOGUE_NONE
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
            and str(m_codebook) == "nf4"
            and not bool(use_cautious)
            and not bool(m_nf4_sr)
        )

    @staticmethod
    def _resolve_raw_stream(device: Any, stream: Any | None) -> int:
        import torch

        if stream is not None:
            if isinstance(stream, int):
                return stream
            if hasattr(stream, "cuda_stream"):
                return int(stream.cuda_stream)
        return int(torch.cuda.current_stream(device).cuda_stream)

    def step_single(
        self,
        *,
        param: Any,
        grad: Any,
        m_q: Any,
        v_q: Any,
        m_scale: Any,
        v_scale: Any,
        kahan_i8: Any | None,
        lr_t: Any,
        inv_bc1_t: Any,
        inv_bc2_t: Any,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: Any,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
    ) -> None:
        """Single-launch Blackwell ``v4`` step conforming to ``ZipSRKernelBackend.step_single``."""
        if int(weight_mode) != WEIGHT_MODE_BF16_SR_NOECO or int(epilogue) != EPILOGUE_NONE:
            raise ValueError(f"SleekZipSRBackend supports weight_mode=1, epilogue=0; got ({weight_mode}, {epilogue})")
        del kahan_i8, epilogue_buffers
        sz = _load_sleek_zipsr()
        nk = self._get_single_kernel()
        numel = int(param.numel())
        n_blocks = (numel + 127) // 128
        blks_per_cta = 4 * sz.ZIPSR_V3_BLOCKS_PER_WARP
        grid_x = max(1, (n_blocks + blks_per_cta - 1) // blks_per_cta)
        raw_stream = self._resolve_raw_stream(param.device, stream)
        seed32 = int((int(seed_u64) ^ (int(seed_u64) >> 32)) & 0xFFFFFFFF)
        nk.launch(
            (grid_x, 1, 1),
            (128, 1, 1),
            [
                param,
                grad,
                m_q,
                v_q,
                m_scale,
                v_scale,
                lr_t,
                inv_bc1_t,
                inv_bc2_t,
                step_t,
                ("u32", numel),
                ("u32", seed32),
                ("u32", int(param_id) & 0xFFFFFFFF),
                ("f32", float(wd)),
                ("f32", float(beta1)),
                ("f32", float(beta2)),
                ("f32", float(eps)),
            ],
            stream=raw_stream,
            pdl=self.use_pdl,
        )

    def prepare_multi(
        self,
        *,
        params: Sequence[Any],
        grads: Sequence[Any],
        m_qs: Sequence[Any],
        v_qs: Sequence[Any],
        m_scales: Sequence[Any],
        v_scales: Sequence[Any],
        param_ids: Sequence[int],
    ) -> SleekMultiTensorPlan:
        """Build (or reuse) a GPU descriptor table for ``step_multi`` outside CUDA Graph capture."""
        import torch

        n = len(params)
        if n == 0:
            raise ValueError("prepare_multi requires at least one parameter")
        if not (len(grads) == len(m_qs) == len(v_qs) == len(m_scales) == len(v_scales) == len(param_ids) == n):
            raise ValueError("prepare_multi: all per-tensor sequences must have identical length")

        ptr_key = tuple(
            (
                int(p.data_ptr()),
                int(g.data_ptr()),
                int(mq.data_ptr()),
                int(vq.data_ptr()),
                int(sm.data_ptr()),
                int(sv.data_ptr()),
                int(p.numel()),
                int(pid) & 0xFFFFFFFF,
            )
            for p, g, mq, vq, sm, sv, pid in zip(params, grads, m_qs, v_qs, m_scales, v_scales, param_ids)
        )
        dev = params[0].device
        cache_key = (dev, ptr_key)
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SleekZipSRBackend.step_multi: descriptor addresses changed during CUDA Graph capture; "
                "call prepare_multi() or run 1 warmup step with fixed buffers before capture."
            )

        desc_bytes = bytearray()
        blk_ends: list[int] = []
        cur_blk = 0
        for p_ptr, g_ptr, mq_ptr, vq_ptr, sm_ptr, sv_ptr, numel, pid32 in ptr_key:
            n_blocks = max(1, (numel + 127) // 128)
            desc_bytes.extend(
                struct.pack("<6Q4I", p_ptr, g_ptr, mq_ptr, vq_ptr, sm_ptr, sv_ptr, cur_blk, numel, pid32, 0)
            )
            cur_blk += n_blocks
            blk_ends.append(cur_blk)
        desc_gpu = torch.from_numpy(np.frombuffer(desc_bytes, dtype=np.uint8).copy()).to(device=dev)
        ends_gpu = torch.from_numpy(np.asarray(blk_ends, dtype=np.int32)).to(device=dev)
        plan = SleekMultiTensorPlan(
            ptr_key=ptr_key,
            desc_gpu=desc_gpu,
            ends_gpu=ends_gpu,
            num_tensors=n,
            total_blocks=cur_blk,
            device=dev,
        )
        self._plan_cache[cache_key] = plan
        return plan

    def step_multi(
        self,
        *,
        params: Sequence[Any],
        grads: Sequence[Any],
        m_qs: Sequence[Any],
        v_qs: Sequence[Any],
        m_scales: Sequence[Any],
        v_scales: Sequence[Any],
        kahan_i8s: Sequence[Any | None] | None = None,
        lr_t: Any,
        inv_bc1_t: Any,
        inv_bc2_t: Any,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: Any,
        param_ids: Sequence[int],
        weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
        epilogue: int = EPILOGUE_NONE,
        epilogue_buffers: Sequence[Any | None] | None = None,
        stream: Any | None = None,
        plan: SleekMultiTensorPlan | None = None,
    ) -> None:
        """Unified single-launch multi-tensor Blackwell ``v4`` step (``N >= 1``, CUDAGraph + PDL safe)."""
        if int(weight_mode) != WEIGHT_MODE_BF16_SR_NOECO or int(epilogue) != EPILOGUE_NONE:
            raise ValueError(f"SleekZipSRBackend supports weight_mode=1, epilogue=0; got ({weight_mode}, {epilogue})")
        del kahan_i8s, epilogue_buffers
        if plan is None:
            plan = self.prepare_multi(
                params=params,
                grads=grads,
                m_qs=m_qs,
                v_qs=v_qs,
                m_scales=m_scales,
                v_scales=v_scales,
                param_ids=param_ids,
            )
        sz = _load_sleek_zipsr()
        nk = self._get_mt_kernel()
        blks_per_cta = 4 * sz.ZIPSR_V3_BLOCKS_PER_WARP
        grid_x = max(1, (plan.total_blocks + blks_per_cta - 1) // blks_per_cta)
        raw_stream = self._resolve_raw_stream(plan.device, stream)
        seed32 = int((int(seed_u64) ^ (int(seed_u64) >> 32)) & 0xFFFFFFFF)
        nk.launch(
            (grid_x, 1, 1),
            (128, 1, 1),
            [
                plan.desc_gpu,
                plan.ends_gpu,
                ("u32", plan.num_tensors),
                ("u32", plan.total_blocks),
                lr_t,
                inv_bc1_t,
                inv_bc2_t,
                step_t,
                ("u32", seed32),
                ("f32", float(wd)),
                ("f32", float(beta1)),
                ("f32", float(beta2)),
                ("f32", float(eps)),
            ],
            stream=raw_stream,
            pdl=self.use_pdl,
        )


def register_sleek_backend(**kwargs: Any) -> SleekZipSRBackend:
    """Instantiate and register ``SleekZipSRBackend`` with ``zipsr_adamw.kernels.plugin_api``."""
    from zipsr_adamw.kernels.plugin_api import register_kernel_backend

    backend = SleekZipSRBackend(**kwargs)
    register_kernel_backend(backend, replace=True)
    return backend


__all__ = ["SleekMultiTensorPlan", "SleekZipSRBackend", "register_sleek_backend"]
