# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Real orthonormal spherical harmonics (``l_max in 0..4``, fwd + analytic bwd)."""
from __future__ import annotations

import math
from typing import Any

from sleek.ptx import alloc_like as _alloc_like

from ._common import _dt_str, _raw_stream
from ._ptx_sh import get_sh_kernel

__all__ = ["spherical_harmonics", "spherical_harmonics_backward"]


def spherical_harmonics(
    vecs: Any,
    *,
    l_max: int = 3,
    normalize: bool = True,
    normalization: str = "component",
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Compute real orthonormal spherical harmonics ``Y_l^m(vecs)`` for ``l = 0..l_max`` (``l_max <= 4``).

    Single fused register-only PTX kernel (``0 B`` spills across ``sm_120a``, ``sm_100f``, ``sm_103f``).
    Accepts ``vecs`` of shape ``(..., 3)`` (``float32`` or ``bfloat16``) and returns ``(..., (l_max+1)^2)``.
    Pass pre-allocated ``out`` for zero-allocation ``CUDAGraph`` capture.
    """
    shape = tuple(int(x) for x in vecs.shape)
    if len(shape) < 1 or shape[-1] != 3:
        raise ValueError(f"spherical_harmonics expects shape (..., 3), got {shape}")
    n = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    n_out = (int(l_max) + 1) * (int(l_max) + 1)
    dt = _dt_str(vecs)
    out_t = out if out is not None else _alloc_like(vecs, shape[:-1] + (n_out,), dt)
    if n == 0:
        return out_t
    nk = get_sh_kernel(target, int(l_max), bool(normalize), str(normalization), dt, False)
    nk.launch(
        ((n + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(vecs.data_ptr())), ("u64", int(out_t.data_ptr())), ("u32", n)],
        stream=_raw_stream(vecs, stream),
    )
    return out_t


def spherical_harmonics_backward(
    vecs: Any,
    grad_out: Any,
    *,
    l_max: int = 3,
    normalize: bool = True,
    normalization: str = "component",
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Analytic register-only backward for ``spherical_harmonics`` returning ``d_vecs`` of shape ``vecs.shape``."""
    shape = tuple(int(x) for x in vecs.shape)
    n = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    dt = _dt_str(vecs)
    dvecs = out if out is not None else _alloc_like(vecs, shape, dt)
    if n == 0:
        return dvecs
    nk = get_sh_kernel(target, int(l_max), bool(normalize), str(normalization), dt, True)
    nk.launch(
        ((n + 255) // 256, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(vecs.data_ptr())),
            ("u64", int(grad_out.data_ptr())),
            ("u64", int(dvecs.data_ptr())),
            ("u32", n),
        ],
        stream=_raw_stream(vecs, stream),
    )
    return dvecs
