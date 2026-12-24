# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional Blackwell PTX backend adapter (v2) for ``zipsr_adamw.kernels.plugin_api``.

Conforms to the public ``ZipSRKernelBackend`` plugin protocol introduced on
``a2o-labs/zipsr-adamw`` ``main`` (``a8311db+`` / ``v0.2.8.0``), backed end-to-end by
Blackwell ``v4_ext`` PTX 8.8 (``scalar_abi="plugin_0d"``, ``0 B`` spills, ``<=64`` regs,
``fence_lint=PASS``, ``pdl_lint=PASS``):
  - ``step_single(...)`` — ``v4_ext`` single-tensor PTX kernel supporting both
    ``weight_mode=1`` (``bf16_sr_noeco``) and ``weight_mode=2`` (``bf16_int8_kahan``
    per-element ULP-relative int8 Kahan, zero extra scale tensor), ``param_dtype=bf16``,
    ``grad_dtype in (bf16, fp32)``, and exact per-tensor Cautious masking
    (``use_cautious=True`` by default, matching ``TritonZipSRKernelBackend`` and
    ``verify_backend_conformance``, plus optional ``use_cautious=False`` and
    ``cautious_mode="blockwise_clamped"``). Fails closed with ``ValueError`` when
    ``numel % 128 != 0``. Zero host syncs, ``torch.cuda.CUDAGraph``-capturable, PDL-enabled.
  - ``prepare_multi(...)`` / ``step_multi(...)`` — clean multi-tensor descriptor-table hook
    proposed for ``zipsr-adamw v0.2.8.0`` (``1`` single fused launch when non-cautious or
    ``blockwise_clamped``, or fused 2-pass PDL Pass-1 count + Pass-2 update for exact
    per-tensor Cautious across any ``N >= 1`` mixed bf16/fp32-grad bucket).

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
WEIGHT_MODE_BF16_INT8_KAHAN = 2
EPILOGUE_NONE = 0

_SUPPORTED_WEIGHT_MODES = (WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_BF16_INT8_KAHAN)
_WEIGHT_MODE_STR_MAP = {
    "bf16_sr_noeco": WEIGHT_MODE_BF16_SR_NOECO,
    "bf16_int8_kahan": WEIGHT_MODE_BF16_INT8_KAHAN,
}

_LOCAL_MOD: Any | None = None


def _load_v4_ext() -> Any:
    global _LOCAL_MOD
    if _LOCAL_MOD is not None:
        return _LOCAL_MOD
    mod_name = "zipsr_v4_ext_ptx"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        _LOCAL_MOD = cached
        return cached
    mod_path = Path(__file__).resolve().parent / "zipsr_v4_ext_ptx.py"
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load local Sleek v4_ext PTX module at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _LOCAL_MOD = mod
    return mod


def _parse_weight_mode(weight_mode: int | str) -> int | None:
    if isinstance(weight_mode, str):
        return _WEIGHT_MODE_STR_MAP.get(weight_mode)
    try:
        wm = int(weight_mode)
    except (TypeError, ValueError):
        return None
    return wm if wm in _SUPPORTED_WEIGHT_MODES else None


@dataclass(frozen=True)
class SleekMultiTensorPlan:
    """Reusable GPU descriptor table for zero-overhead ``step_multi`` & CUDA Graph capture."""

    ptr_key: tuple[tuple[Any, ...], ...]
    desc_gpu: Any  # torch.Tensor[uint8] (96 B/tensor)
    ends_gpu: Any  # torch.Tensor[int32] (prefix-sum block ends)
    caut_desc_gpu: Any | None  # torch.Tensor[uint8] (48 B/tensor) for Pass-1 per-tensor Cautious
    caut_ends_gpu: Any | None  # torch.Tensor[int32]
    c_cnt_gpu: Any | None  # torch.Tensor[int32] (N,) per-tensor active count scratch
    num_tensors: int
    total_blocks: int
    weight_mode: int
    use_cautious: bool
    cautious_mode: str
    device: Any


class SleekZipSRBackend:
    """Blackwell PTX ``v4_ext`` (``.f32x2`` + ``CREDUX`` + PDL + ULP Kahan + Cautious) backend."""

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
        use_cautious: bool = True,
        cautious_mode: str = "per_tensor",
        allow_spill: bool = False,
    ) -> None:
        if cautious_mode not in ("per_tensor", "blockwise_clamped"):
            raise ValueError(
                f"SleekZipSRBackend cautious_mode must be 'per_tensor' or 'blockwise_clamped', got {cautious_mode!r}"
            )
        self._target_override = target
        self._resolved_target: str | None = None
        self.use_hw_cvt_rs = use_hw_cvt_rs
        self.use_pdl = bool(use_pdl)
        self.use_cautious = bool(use_cautious)
        self.cautious_mode = str(cautious_mode)
        self.allow_spill = bool(allow_spill)
        self._single_cache: dict[tuple[Any, ...], NativeKernel] = {}
        self._mt_cache: dict[tuple[Any, ...], NativeKernel] = {}
        self._caut_cache: dict[tuple[Any, ...], NativeKernel] = {}
        self._single_caut_cnt: dict[Any, Any] = {}
        self._plan_cache: dict[tuple[Any, ...], SleekMultiTensorPlan] = {}

    def _eff_target(self) -> str:
        if self._resolved_target is None:
            prefer_arch = (self._target_override is None) and (self.use_hw_cvt_rs is not False)
            self._resolved_target = str(resolve_target(self._target_override, prefer_arch_specific=prefer_arch))
        return self._resolved_target

    def _get_caut_count_kernel(self, *, multi_tensor: bool) -> NativeKernel:
        tgt = self._eff_target()
        key = (tgt, bool(multi_tensor), self.use_pdl)
        nk = self._caut_cache.get(key)
        if nk is None:
            ext = _load_v4_ext()
            kname, cubin, _, _ = ext.compile_zipsr_cautious_count_cubin(
                tgt,
                bool(multi_tensor),
                self.allow_spill,
                blocks_per_warp=ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=self.use_pdl,
                scalar_abi="plugin_0d",
            )
            nk = NativeKernel(cubin, kname)
            self._caut_cache[key] = nk
        return nk

    def _get_single_kernel(
        self,
        *,
        use_kahan: bool,
        use_cautious: bool,
        cautious_mode: str,
    ) -> NativeKernel:
        tgt = self._eff_target()
        eff_cmode = cautious_mode if use_cautious else "per_tensor"
        key = (tgt, self.use_hw_cvt_rs, self.use_pdl, bool(use_kahan), bool(use_cautious), eff_cmode)
        nk = self._single_cache.get(key)
        if nk is None:
            ext = _load_v4_ext()
            kname, cubin, _, _ = ext.compile_zipsr_v4_ext_cubin(
                tgt,
                not bool(use_kahan),
                self.use_hw_cvt_rs,
                self.allow_spill,
                multi_tensor=False,
                blocks_per_warp=ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=self.use_pdl,
                use_kahan=bool(use_kahan),
                use_cautious=bool(use_cautious),
                cautious_mode=eff_cmode,
                scalar_abi="plugin_0d",
            )
            nk = NativeKernel(cubin, kname)
            self._single_cache[key] = nk
        return nk

    def _get_mt_kernel(
        self,
        *,
        use_kahan: bool,
        use_cautious: bool,
        cautious_mode: str,
    ) -> NativeKernel:
        tgt = self._eff_target()
        eff_cmode = cautious_mode if use_cautious else "per_tensor"
        key = (tgt, self.use_hw_cvt_rs, self.use_pdl, bool(use_kahan), bool(use_cautious), eff_cmode)
        nk = self._mt_cache.get(key)
        if nk is None:
            ext = _load_v4_ext()
            kname, cubin, _, _ = ext.compile_zipsr_v4_ext_cubin(
                tgt,
                not bool(use_kahan),
                self.use_hw_cvt_rs,
                self.allow_spill,
                multi_tensor=True,
                blocks_per_warp=ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=self.use_pdl,
                use_kahan=bool(use_kahan),
                use_cautious=bool(use_cautious),
                cautious_mode=eff_cmode,
                scalar_abi="plugin_0d",
            )
            nk = NativeKernel(cubin, kname)
            self._mt_cache[key] = nk
        return nk

    def _get_single_caut_cnt(self, device: Any) -> Any:
        import torch

        dev = torch.device(device)
        buf = self._single_caut_cnt.get(dev)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SleekZipSRBackend.step_single: call prepare_single(device) or run 1 warmup step "
                    "before CUDA Graph capture when use_cautious=True and cautious_mode='per_tensor'."
                )
            buf = torch.zeros((1,), dtype=torch.int32, device=dev)
            self._single_caut_cnt[dev] = buf
        return buf

    def prepare_single(
        self,
        device: Any,
        *,
        weight_mode: int | str = WEIGHT_MODE_BF16_SR_NOECO,
        use_cautious: bool | None = None,
        cautious_mode: str | None = None,
    ) -> None:
        """Eagerly allocate scratch and compile kernels for ``step_single`` before CUDA Graph capture."""
        wm = _parse_weight_mode(weight_mode)
        if wm is None:
            raise ValueError(f"Unsupported weight_mode {weight_mode!r}; expected 1 (bf16_sr_noeco) or 2 (bf16_int8_kahan)")
        eff_caut = self.use_cautious if use_cautious is None else bool(use_cautious)
        eff_cmode = self.cautious_mode if cautious_mode is None else str(cautious_mode)
        use_kahan = wm == WEIGHT_MODE_BF16_INT8_KAHAN
        if eff_caut and eff_cmode == "per_tensor":
            self._get_single_caut_cnt(device)
            self._get_caut_count_kernel(multi_tensor=False)
        self._get_single_kernel(use_kahan=use_kahan, use_cautious=eff_caut, cautious_mode=eff_cmode)

    def supports(
        self,
        *,
        device: Any,
        cc: tuple[int, int] | None,
        weight_mode: int | str,
        epilogue: int,
        param_dtype: Any,
        grad_dtype: Any,
        m_codebook: str = "nf4",
        use_cautious: bool | None = None,
        m_nf4_sr: bool = False,
    ) -> bool:
        import torch

        del use_cautious  # Both True and False are natively supported by v4_ext.
        dev = torch.device(device)
        if dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
            return False
        if cc is None and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            cc = torch.cuda.get_device_capability(idx)
        if cc is None or cc[0] < 10:
            return False
        wm = _parse_weight_mode(weight_mode)
        return (
            wm is not None
            and int(epilogue) == EPILOGUE_NONE
            and param_dtype == torch.bfloat16
            and grad_dtype in (torch.bfloat16, torch.float32)
            and str(m_codebook) == "nf4"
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

    @staticmethod
    def _zero_on_stream(buf: Any, device: Any, stream: Any | None) -> None:
        import torch

        if stream is None:
            buf.zero_()
            return
        if isinstance(stream, int):
            with torch.cuda.stream(torch.cuda.ExternalStream(stream, device=device)):
                buf.zero_()
            return
        with torch.cuda.stream(stream):
            buf.zero_()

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
        weight_mode: int | str,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
        use_cautious: bool | None = None,
        cautious_mode: str | None = None,
    ) -> None:
        """Blackwell ``v4_ext`` step conforming to ``ZipSRKernelBackend.step_single``."""
        import torch

        del epilogue_buffers
        wm = _parse_weight_mode(weight_mode)
        if wm is None or int(epilogue) != EPILOGUE_NONE:
            raise ValueError(
                f"SleekZipSRBackend supports weight_mode in (1, 2), epilogue=0; got ({weight_mode!r}, {epilogue!r})"
            )
        if param.dtype != torch.bfloat16 or grad.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"SleekZipSRBackend requires bf16 param and bf16/fp32 grad; got ({param.dtype}, {grad.dtype})"
            )
        numel = int(param.numel())
        if numel <= 0 or (numel % self.block_size) != 0:
            raise ValueError(f"SleekZipSRBackend requires numel > 0 and numel % {self.block_size} == 0; got {numel}")
        if not param.is_contiguous() or not grad.is_contiguous():
            raise ValueError("SleekZipSRBackend requires contiguous param and grad tensors")

        use_kahan = wm == WEIGHT_MODE_BF16_INT8_KAHAN
        if use_kahan:
            if kahan_i8 is None:
                raise ValueError("SleekZipSRBackend weight_mode=bf16_int8_kahan requires non-None kahan_i8 tensor")
            if not kahan_i8.is_contiguous() or int(kahan_i8.numel()) < numel:
                raise ValueError(
                    f"SleekZipSRBackend kahan_i8 must be contiguous with numel >= {numel}; got {int(kahan_i8.numel())}"
                )

        eff_caut = self.use_cautious if use_cautious is None else bool(use_cautious)
        eff_cmode = self.cautious_mode if cautious_mode is None else str(cautious_mode)
        if eff_cmode not in ("per_tensor", "blockwise_clamped"):
            raise ValueError(f"Unsupported cautious_mode {eff_cmode!r}")

        ext = _load_v4_ext()
        n_blocks = numel // self.block_size
        blks_per_cta = 4 * ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP
        grid_x = max(1, (n_blocks + blks_per_cta - 1) // blks_per_cta)
        raw_stream = self._resolve_raw_stream(param.device, stream)
        g_is_f32 = grad.dtype == torch.float32
        flags = (1 if eff_caut else 0) | (2 if g_is_f32 else 0)

        c_cnt_buf = None
        if eff_caut and eff_cmode == "per_tensor":
            c_cnt_buf = self._get_single_caut_cnt(param.device)
            self._zero_on_stream(c_cnt_buf, param.device, stream)
            nk_cc = self._get_caut_count_kernel(multi_tensor=False)
            cc_flags = 2 if g_is_f32 else 0
            nk_cc.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                [
                    grad,
                    m_q,
                    m_scale,
                    c_cnt_buf,
                    ("u32", numel),
                    ("u32", cc_flags),
                    ("f32", float(beta1)),
                ],
                stream=raw_stream,
                pdl=self.use_pdl,
            )

        nk = self._get_single_kernel(use_kahan=use_kahan, use_cautious=eff_caut, cautious_mode=eff_cmode)
        seed32 = int((int(seed_u64) ^ (int(seed_u64) >> 32)) & 0xFFFFFFFF)
        args: list[Any] = [param, grad, m_q, v_q, m_scale, v_scale]
        if use_kahan:
            args.append(kahan_i8)
        if c_cnt_buf is not None:
            args.append(c_cnt_buf)
        args.extend(
            [
                lr_t,
                inv_bc1_t,
                inv_bc2_t,
                step_t,
                ("u32", numel),
                ("u32", seed32),
                ("u32", int(param_id) & 0xFFFFFFFF),
                ("u32", flags),
                ("f32", float(wd)),
                ("f32", float(beta1)),
                ("f32", float(beta2)),
                ("f32", float(eps)),
            ]
        )
        nk.launch(
            (grid_x, 1, 1),
            (128, 1, 1),
            args,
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
        kahan_i8s: Sequence[Any | None] | None = None,
        weight_mode: int | str = WEIGHT_MODE_BF16_SR_NOECO,
        use_cautious: bool | None = None,
        cautious_mode: str | None = None,
        lr_scales: Sequence[float] | None = None,
        wd_scales: Sequence[float] | None = None,
    ) -> SleekMultiTensorPlan:
        """Build (or reuse) a GPU descriptor plan for ``step_multi`` outside CUDA Graph capture."""
        import torch

        wm = _parse_weight_mode(weight_mode)
        if wm is None:
            raise ValueError(f"Unsupported weight_mode {weight_mode!r}; expected 1 (bf16_sr_noeco) or 2 (bf16_int8_kahan)")
        use_kahan = wm == WEIGHT_MODE_BF16_INT8_KAHAN
        eff_caut = self.use_cautious if use_cautious is None else bool(use_cautious)
        eff_cmode = self.cautious_mode if cautious_mode is None else str(cautious_mode)
        if eff_cmode not in ("per_tensor", "blockwise_clamped"):
            raise ValueError(f"Unsupported cautious_mode {eff_cmode!r}")

        n = len(params)
        if n == 0:
            raise ValueError("prepare_multi requires at least one parameter")
        if not (len(grads) == len(m_qs) == len(v_qs) == len(m_scales) == len(v_scales) == len(param_ids) == n):
            raise ValueError("prepare_multi: all per-tensor sequences must have identical length")
        if use_kahan and (kahan_i8s is None or len(kahan_i8s) != n):
            raise ValueError("prepare_multi: bf16_int8_kahan requires kahan_i8s with matching length")
        if lr_scales is not None and len(lr_scales) != n:
            raise ValueError("prepare_multi: lr_scales length mismatch")
        if wd_scales is not None and len(wd_scales) != n:
            raise ValueError("prepare_multi: wd_scales length mismatch")

        lrs = [1.0] * n if lr_scales is None else [float(x) for x in lr_scales]
        wds = [1.0] * n if wd_scales is None else [float(x) for x in wd_scales]
        kh_list: list[Any | None] = [None] * n if (not use_kahan or kahan_i8s is None) else list(kahan_i8s)

        entries: list[tuple[Any, ...]] = []
        for i, (p, g, mq, vq, sm, sv, pid, kh) in enumerate(
            zip(params, grads, m_qs, v_qs, m_scales, v_scales, param_ids, kh_list)
        ):
            if p.dtype != torch.bfloat16 or g.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"prepare_multi[{i}]: requires bf16 param and bf16/fp32 grad; got ({p.dtype}, {g.dtype})")
            numel = int(p.numel())
            if numel <= 0 or (numel % self.block_size) != 0:
                raise ValueError(
                    f"prepare_multi[{i}]: requires numel > 0 and numel % {self.block_size} == 0; got {numel}"
                )
            if not p.is_contiguous() or not g.is_contiguous():
                raise ValueError(f"prepare_multi[{i}]: param and grad must be contiguous")
            cq_ptr = 0
            if use_kahan:
                if kh is None or (not kh.is_contiguous()) or int(kh.numel()) < numel:
                    raise ValueError(f"prepare_multi[{i}]: invalid kahan_i8 buffer")
                cq_ptr = int(kh.data_ptr())
            g_is_f32 = 1 if g.dtype == torch.float32 else 0
            entries.append(
                (
                    int(p.data_ptr()),
                    int(g.data_ptr()),
                    int(mq.data_ptr()),
                    int(vq.data_ptr()),
                    int(sm.data_ptr()),
                    int(sv.data_ptr()),
                    cq_ptr,
                    numel,
                    int(pid) & 0xFFFFFFFF,
                    g_is_f32,
                    lrs[i],
                    wds[i],
                )
            )

        ptr_key = tuple(entries)
        dev = params[0].device
        cache_key = (dev, wm, eff_caut, eff_cmode, ptr_key)
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SleekZipSRBackend.step_multi: descriptor addresses changed during CUDA Graph capture; "
                "call prepare_multi() or run 1 warmup step with fixed buffers before capture."
            )

        use_pt_caut = eff_caut and (eff_cmode == "per_tensor")
        c_cnt_gpu = torch.zeros((n,), dtype=torch.int32, device=dev) if use_pt_caut else None
        c_cnt_base = int(c_cnt_gpu.data_ptr()) if c_cnt_gpu is not None else 0

        desc_bytes = bytearray()
        caut_desc_bytes = bytearray()
        blk_ends: list[int] = []
        cur_blk = 0
        for idx, (p_ptr, g_ptr, mq_ptr, vq_ptr, sm_ptr, sv_ptr, cq_ptr, numel, pid32, g_is_f32, lr_s, wd_s) in enumerate(
            entries
        ):
            n_blocks = numel // self.block_size
            flags = (1 if eff_caut else 0) | (2 if g_is_f32 else 0)
            ccnt_ptr = (c_cnt_base + 4 * idx) if use_pt_caut else 0
            desc_bytes.extend(
                struct.pack(
                    "<8Q4I2f2I",
                    p_ptr,
                    g_ptr,
                    mq_ptr,
                    vq_ptr,
                    sm_ptr,
                    sv_ptr,
                    cq_ptr,
                    ccnt_ptr,
                    cur_blk,
                    numel,
                    pid32,
                    flags,
                    lr_s,
                    wd_s,
                    0,
                    0,
                )
            )
            if use_pt_caut:
                caut_desc_bytes.extend(
                    struct.pack(
                        "<4Q4I",
                        g_ptr,
                        mq_ptr,
                        sm_ptr,
                        0,
                        cur_blk,
                        numel,
                        2 if g_is_f32 else 0,
                        idx,
                    )
                )
            cur_blk += n_blocks
            blk_ends.append(cur_blk)

        desc_gpu = torch.from_numpy(np.frombuffer(desc_bytes, dtype=np.uint8).copy()).to(device=dev)
        ends_gpu = torch.from_numpy(np.asarray(blk_ends, dtype=np.int32)).to(device=dev)
        caut_desc_gpu = (
            torch.from_numpy(np.frombuffer(caut_desc_bytes, dtype=np.uint8).copy()).to(device=dev)
            if use_pt_caut
            else None
        )
        caut_ends_gpu = ends_gpu if use_pt_caut else None
        plan = SleekMultiTensorPlan(
            ptr_key=ptr_key,
            desc_gpu=desc_gpu,
            ends_gpu=ends_gpu,
            caut_desc_gpu=caut_desc_gpu,
            caut_ends_gpu=caut_ends_gpu,
            c_cnt_gpu=c_cnt_gpu,
            num_tensors=n,
            total_blocks=cur_blk,
            weight_mode=wm,
            use_cautious=eff_caut,
            cautious_mode=eff_cmode,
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
        weight_mode: int | str = WEIGHT_MODE_BF16_SR_NOECO,
        epilogue: int = EPILOGUE_NONE,
        epilogue_buffers: Sequence[Any | None] | None = None,
        use_cautious: bool | None = None,
        cautious_mode: str | None = None,
        lr_scales: Sequence[float] | None = None,
        wd_scales: Sequence[float] | None = None,
        stream: Any | None = None,
        plan: SleekMultiTensorPlan | None = None,
    ) -> None:
        """Proposed ``zipsr-adamw v0.2.8.0`` fused multi-tensor Blackwell ``v4_ext`` step (``N >= 1``)."""
        del epilogue_buffers
        wm = _parse_weight_mode(weight_mode)
        if wm is None or int(epilogue) != EPILOGUE_NONE:
            raise ValueError(
                f"SleekZipSRBackend supports weight_mode in (1, 2), epilogue=0; got ({weight_mode!r}, {epilogue!r})"
            )
        if plan is None:
            plan = self.prepare_multi(
                params=params,
                grads=grads,
                m_qs=m_qs,
                v_qs=v_qs,
                m_scales=m_scales,
                v_scales=v_scales,
                param_ids=param_ids,
                kahan_i8s=kahan_i8s,
                weight_mode=wm,
                use_cautious=use_cautious,
                cautious_mode=cautious_mode,
                lr_scales=lr_scales,
                wd_scales=wd_scales,
            )
        ext = _load_v4_ext()
        use_kahan = plan.weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN
        blks_per_cta = 4 * ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP
        grid_x = max(1, (plan.total_blocks + blks_per_cta - 1) // blks_per_cta)
        raw_stream = self._resolve_raw_stream(plan.device, stream)

        if plan.c_cnt_gpu is not None:
            self._zero_on_stream(plan.c_cnt_gpu, plan.device, stream)
            nk_cc = self._get_caut_count_kernel(multi_tensor=True)
            nk_cc.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                [
                    plan.caut_desc_gpu,
                    plan.caut_ends_gpu,
                    plan.c_cnt_gpu,
                    ("u32", plan.num_tensors),
                    ("u32", plan.total_blocks),
                    ("f32", float(beta1)),
                ],
                stream=raw_stream,
                pdl=self.use_pdl,
            )

        nk = self._get_mt_kernel(
            use_kahan=use_kahan,
            use_cautious=plan.use_cautious,
            cautious_mode=plan.cautious_mode,
        )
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


__all__ = [
    "EPILOGUE_NONE",
    "WEIGHT_MODE_BF16_INT8_KAHAN",
    "WEIGHT_MODE_BF16_SR_NOECO",
    "SleekMultiTensorPlan",
    "SleekZipSRBackend",
    "register_sleek_backend",
]
