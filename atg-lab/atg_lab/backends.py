# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional GPU backend adapter for atg-lab.

Default backend is pure CPU NumPy (`backend="cpu"`), requiring no GPU and no PyTorch.
When `--backend sleek` is explicitly passed on a Blackwell GPU, BF16 unbiased stochastic
rounding runs through public `sleek.quant` and `sleek.ptx` primitives (0 B stack spills).
"""
from __future__ import annotations

import numpy as np

from .arithmetic import quantize_bf16_sr

_KERNEL_CACHE: dict[tuple[str, bool], object] = {}


def sleek_available() -> bool:
    try:
        import sleek

        return bool(sleek.cuda.is_available())
    except (ImportError, OSError, RuntimeError):
        return False


def _get_bf16_sr_kernel(target: str, use_hw: bool):
    key = (target, use_hw)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    import sleek
    from sleek import ptx as sptx
    from sleek import quant as squant

    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        ".visible .entry atg_bf16_sr(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n,",
        "    .param .u32 p_seed",
        ") {",
        "    .reg .pred %p_oob, %p_fin;",
        "    .reg .b16 %h_out, %sr_u16, %rn_u16;",
        "    .reg .b32 %r_n, %r_seed, %r_zero, %r_ctaid, %r_ntid, %r_tid, %r_idx, %r_rng;",
        "    .reg .b32 %tmp_u0, %tmp_u1, %tmp_u2, %rs_r, %rs_d;",
        "    .reg .f32 %f0;",
        "    .reg .b64 %rd_in, %rd_out, %rd_off, %rd_ptr;",
        "    ld.param.u64 %rd_in, [p_in];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_n, [p_n];",
        "    ld.param.u32 %r_seed, [p_seed];",
        "    mov.u32 %r_zero, 0;",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_idx, %r_ctaid, %r_ntid, %r_tid;",
        "    setp.ge.u32 %p_oob, %r_idx, %r_n;",
        "    @%p_oob bra DONE;",
        "    mul.wide.u32 %rd_off, %r_idx, 4;",
        "    add.u64 %rd_ptr, %rd_in, %rd_off;",
        "    ld.global.f32 %f0, [%rd_ptr];",
    ]
    squant.emit_ptx_lowbias32(lines, "%r_rng", "%r_seed", "%r_zero", "%r_zero", "%r_idx")
    squant.emit_ptx_bf16_round(lines, "%f0", "%r_rng", "%h_out", stochastic=True, use_hw_cvt_rs=use_hw)
    lines.extend(
        [
            "    mul.wide.u32 %rd_off, %r_idx, 2;",
            "    add.u64 %rd_ptr, %rd_out, %rd_off;",
            "    st.global.u16 [%rd_ptr], %h_out;",
            "DONE:",
            "    ret;",
            "}",
        ]
    )
    ptx_src = "\n".join(lines) + "\n"
    cubin, _stats = sptx.compile_ptx_to_cubin(ptx_src, target=target)
    nk = sleek.NativeKernel(cubin, "atg_bf16_sr")
    _KERNEL_CACHE[key] = nk
    return nk


def quantize_bf16_sr_dispatch(x: np.ndarray, *, seed: int = 0, backend: str = "cpu") -> tuple[np.ndarray, str]:
    """Run unbiased FP32 -> BF16 stochastic rounding on CPU (NumPy) or optional Sleek GPU PTX kernel."""
    if backend != "sleek":
        return quantize_bf16_sr(x, seed=seed), "cpu (numpy)"

    import sleek
    from sleek import ptx as sptx
    from sleek import quant as squant

    arr = np.ascontiguousarray(x, dtype=np.float32)
    n = arr.size
    if not sleek.cuda.is_available():
        return quantize_bf16_sr(arr, seed=seed), "cpu fallback (no CUDA GPU detected)"

    target = sptx.resolve_target(prefer_arch_specific=True) or "sm_120a"
    use_hw = squant.supports_hw_bf16_sr(target)
    nk = _get_bf16_sr_kernel(target, use_hw)

    d_in = sleek.from_numpy(arr.reshape(-1)).to("cuda")
    d_out = sleek.empty((n,), dtype=sleek.uint16, device="cuda")
    block = 256
    grid = (n + block - 1) // block
    nk.launch(
        grid=(grid, 1, 1),
        block=(block, 1, 1),
        args=(d_in, d_out, ("u32", int(n)), ("u32", int(seed & 0xFFFFFFFF))),
    )
    sleek.cuda.synchronize()
    u16 = d_out.to("cpu").numpy()
    f32 = squant.bf16_u16_to_f32(u16).reshape(arr.shape)
    hw_tag = "hw cvt.rs" if use_hw else "exact bit-add SR"
    return f32, f"sleek ({target}, {hw_tag})"
