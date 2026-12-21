# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exact clean-room real ``SO(3)`` Clebsch-Gordan coefficients & ``SegmentedTensorProduct``."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from sleek.ptx import alloc_like as _alloc_like

from ._common import _dt_str, _raw_stream, _resolve_eq_target
from ._ptx_stp import compile_stp_cubin, get_stp_kernel

__all__ = ["ChannelWiseTensorProduct", "SegmentedTensorProduct", "o3_clebsch_gordan"]


def _wigner3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Racah formula for integer-spin Wigner 3j symbol (pure stdlib math)."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    if t_min > t_max:
        return 0.0
    fac = math.factorial
    tri = (
        fac(j1 + j2 - j3) * fac(j1 - j2 + j3) * fac(-j1 + j2 + j3)
        / fac(j1 + j2 + j3 + 1)
    )
    pref = math.sqrt(
        tri
        * fac(j1 + m1) * fac(j1 - m1)
        * fac(j2 + m2) * fac(j2 - m2)
        * fac(j3 + m3) * fac(j3 - m3)
    )
    s = 0.0
    for t in range(t_min, t_max + 1):
        denom = (
            fac(t)
            * fac(j3 - j2 + t + m1)
            * fac(j3 - j1 + t - m2)
            * fac(j1 + j2 - j3 - t)
            * fac(j1 - t - m1)
            * fac(j2 - t + m2)
        )
        s += ((-1.0) ** t) / denom
    sign = (-1.0) ** (j1 - j2 - m3)
    return float(sign * pref * s)


def _complex_to_real_sh_matrix(ell: int) -> np.ndarray:
    """Unitary matrix ``U`` mapping complex Condon-Shortley ``Y_l^m`` to real Cartesian ``Y_l^m``."""
    d = 2 * ell + 1
    u = np.zeros((d, d), dtype=np.complex128)
    inv_s2 = 1.0 / math.sqrt(2.0)
    u[ell, ell] = 1.0
    for m in range(1, ell + 1):
        sign = (-1.0) ** m
        u[ell + m, ell + m] = sign * inv_s2
        u[ell + m, ell - m] = inv_s2
        u[ell - m, ell + m] = -1j * sign * inv_s2
        u[ell - m, ell - m] = 1j * inv_s2
    return u


@functools.lru_cache(maxsize=64)
def o3_clebsch_gordan(l1: int, l2: int, l3: int) -> np.ndarray:
    """Exact clean-room real $SO(3)$ Clebsch-Gordan tensor of shape ``(2*l1+1, 2*l2+1, 2*l3+1)``.

    Matches our real Cartesian spherical harmonic basis ``spherical_harmonics(...)`` for both even
    and odd ``l1 + l2 + l3`` parity, normalized so ``sum_{i,j} C[i, j, k]^2 = 1`` for every ``k``.
    """
    d1, d2, d3 = 2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return np.zeros((d1, d2, d3), dtype=np.float64)
    c_cplx = np.zeros((d1, d2, d3), dtype=np.complex128)
    scale = math.sqrt(float(d3))
    for i, m1 in enumerate(range(-l1, l1 + 1)):
        for j, m2 in enumerate(range(-l2, l2 + 1)):
            m3 = m1 + m2
            if -l3 <= m3 <= l3:
                k = m3 + l3
                c_cplx[i, j, k] = ((-1.0) ** (l1 - l2 + m3)) * scale * _wigner3j(l1, l2, l3, m1, m2, -m3)
    u1 = _complex_to_real_sh_matrix(l1)
    u2 = _complex_to_real_sh_matrix(l2)
    u3 = _complex_to_real_sh_matrix(l3)
    c_real = np.einsum("ai,bj,ck,ijk->abc", u1.conj(), u2.conj(), u3, c_cplx)
    if (l1 + l2 + l3) % 2 == 1:
        c_real = c_real / 1j
    out = np.real(c_real)
    out[np.abs(out) < 1e-12] = 0.0
    return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class SegmentedTensorProduct:
    """Clean-room sparse Clebsch-Gordan / equivariant contraction compiler on Blackwell.

    Contracts ``x: [N, C, L1]``, ``y: [N, L2]``, and ``weight: [C, W]`` (or per-edge ``[N, C, W]``)
    into ``out: [N, C, L3]`` without ever materializing ``[N, C, L1, L2]``:

        ``out[n, c, k] = sum_{(i, j, k, w, cg)} cg * weight[..., c, w] * x[n, c, i] * y[n, j]``
    """

    l1: int
    l2: int
    l3: int
    n_weights: int
    instructions: tuple[tuple[int, int, int, int, float], ...]
    per_edge_weight: bool = True
    name: str = "segmented_tp"

    def __post_init__(self) -> None:
        cleaned = tuple(
            (int(i), int(j), int(k), int(w), float(cg))
            for i, j, k, w, cg in self.instructions
            if abs(float(cg)) > 1e-12
        )
        object.__setattr__(self, "instructions", cleaned)
        for i, j, k, w, _ in cleaned:
            if not (0 <= i < self.l1 and 0 <= j < self.l2 and 0 <= k < self.l3 and 0 <= w < self.n_weights):
                raise ValueError(
                    f"STP instruction {(i, j, k, w)} out of bounds for "
                    f"(l1={self.l1}, l2={self.l2}, l3={self.l3}, n_weights={self.n_weights})"
                )

    def inspect(self, *, dt: str = "float32", target: str | None = None) -> dict[str, Any]:
        """CPU static preflight (regs & 0 B stack spills) across forward and backward kernels."""
        tgt = _resolve_eq_target(target)
        kinds = ("fwd", "bwd_dx", "bwd_dy") if self.per_edge_weight else ("fwd", "bwd_dx", "bwd_dy", "bwd_dw_shared")
        out: dict[str, Any] = {"target": tgt, "dt": dt, "nnz_triples": len(self.instructions), "kernels": {}}
        for kind in kinds:
            kn, _, stats, _ = compile_stp_cubin(
                tgt, self.instructions, self.l1, self.l2, self.l3, self.n_weights, self.per_edge_weight, dt, kind, False
            )
            out["kernels"][kind] = {"name": kn, **stats}
        return out

    def explain(self, *, dt: str = "float32", target: str | None = None) -> str:
        info = self.inspect(dt=dt, target=target)
        dense = self.l1 * self.l2 * self.l3
        sparsity = 100.0 * (1.0 - info["nnz_triples"] / max(dense, 1))
        lines = [
            f"SegmentedTensorProduct({self.name!r}) [target={info['target']}, dt={dt}]",
            f"  dims          : L1={self.l1}, L2={self.l2}, L3={self.l3}, weights={self.n_weights} ({'per-edge [N,C,W]' if self.per_edge_weight else 'shared [C,W]'})",
            f"  CG sparsity   : {info['nnz_triples']} non-zero triples / {dense} dense ({sparsity:.1f}% sparse, zero [N,C,L1,L2] intermediate)",
        ]
        for k, st in info["kernels"].items():
            lines.append(f"  kernel[{k:13s}] : regs={st['regs']}, stack={st['stack_bytes']} B")
        return "\n".join(lines)

    def forward(
        self, x: Any, y: Any, weight: Any, *, out: Any = None, target: str | None = None, stream: Any = None
    ) -> Any:
        n, c, l1 = (int(v) for v in x.shape)
        if l1 != self.l1 or tuple(int(v) for v in y.shape) != (n, self.l2):
            raise ValueError(f"Expected x={(n, c, self.l1)}, y={(n, self.l2)}, got {tuple(x.shape)}, {tuple(y.shape)}")
        exp_w = (n, c, self.n_weights) if self.per_edge_weight else (c, self.n_weights)
        if tuple(int(v) for v in weight.shape) != exp_w:
            raise ValueError(f"Expected weight shape {exp_w}, got {tuple(weight.shape)}")
        dt = _dt_str(x)
        out_t = out if out is not None else _alloc_like(x, (n, c, self.l3), dt)
        nk = get_stp_kernel(
            target, self.instructions, self.l1, self.l2, self.l3, self.n_weights, self.per_edge_weight, dt, "fwd"
        )
        nk.launch(
            (n, (c + 127) // 128, 1),
            (128, 1, 1),
            [
                ("u64", int(x.data_ptr())),
                ("u64", int(y.data_ptr())),
                ("u64", int(weight.data_ptr())),
                ("u64", int(out_t.data_ptr())),
                ("u32", n),
                ("u32", c),
            ],
            stream=_raw_stream(x, stream),
        )
        return out_t

    __call__ = forward

    def backward(
        self, x: Any, y: Any, weight: Any, grad_out: Any, *, target: str | None = None, stream: Any = None
    ) -> tuple[Any, Any, Any]:
        n, c, _ = (int(v) for v in x.shape)
        dt = _dt_str(x)
        dx = _alloc_like(x, (n, c, self.l1), dt)
        dy = _alloc_like(y, (n, self.l2), dt)
        dw = _alloc_like(weight, (n, c, self.n_weights) if self.per_edge_weight else (c, self.n_weights), dt)
        raw_s = _raw_stream(x, stream)

        nk_dx = get_stp_kernel(
            target, self.instructions, self.l1, self.l2, self.l3, self.n_weights, self.per_edge_weight, dt, "bwd_dx"
        )
        nk_dx.launch(
            (n, (c + 127) // 128, 1),
            (128, 1, 1),
            [
                ("u64", int(x.data_ptr())),
                ("u64", int(y.data_ptr())),
                ("u64", int(weight.data_ptr())),
                ("u64", int(grad_out.data_ptr())),
                ("u64", int(dx.data_ptr())),
                ("u64", int(dw.data_ptr())),
                ("u32", n),
                ("u32", c),
            ],
            stream=raw_s,
        )

        nk_dy = get_stp_kernel(
            target, self.instructions, self.l1, self.l2, self.l3, self.n_weights, self.per_edge_weight, dt, "bwd_dy"
        )
        nk_dy.launch(
            (n, 1, 1),
            (128, 1, 1),
            [
                ("u64", int(x.data_ptr())),
                ("u64", int(weight.data_ptr())),
                ("u64", int(grad_out.data_ptr())),
                ("u64", int(dy.data_ptr())),
                ("u32", n),
                ("u32", c),
            ],
            stream=raw_s,
        )

        if not self.per_edge_weight:
            nk_dw = get_stp_kernel(
                target, self.instructions, self.l1, self.l2, self.l3, self.n_weights, False, dt, "bwd_dw_shared"
            )
            nk_dw.launch(
                (c, 1, 1),
                (128, 1, 1),
                [
                    ("u64", int(x.data_ptr())),
                    ("u64", int(y.data_ptr())),
                    ("u64", int(grad_out.data_ptr())),
                    ("u64", int(dw.data_ptr())),
                    ("u32", n),
                    ("u32", c),
                ],
                stream=raw_s,
            )
        return dx, dy, dw


def ChannelWiseTensorProduct(
    irreps_in1: tuple[int, ...] | list[int],
    irreps_in2: tuple[int, ...] | list[int],
    irreps_out: tuple[int, ...] | list[int],
    *,
    per_edge_weight: bool = True,
    name: str = "channelwise_tp",
) -> SegmentedTensorProduct:
    """Build an $SO(3)$-equivariant ``SegmentedTensorProduct`` for MACE/NequIP/Allegro channel-wise contractions.

    Each irreps argument is a sequence of angular momentum degrees ``(l_0, l_1, ...)`` (e.g. ``(0, 1, 2)``).
    Every valid selection-rule path ``|l1 - l2| <= l3 <= l1 + l2`` gets its own path weight index and exact
    real Clebsch-Gordan coefficients from ``o3_clebsch_gordan(l1, l2, l3)``.
    """
    off1, off2, off3 = [], [], []
    cur = 0
    for ell in irreps_in1:
        off1.append((int(ell), cur))
        cur += 2 * int(ell) + 1
    l1_tot = cur
    cur = 0
    for ell in irreps_in2:
        off2.append((int(ell), cur))
        cur += 2 * int(ell) + 1
    l2_tot = cur
    cur = 0
    for ell in irreps_out:
        off3.append((int(ell), cur))
        cur += 2 * int(ell) + 1
    l3_tot = cur

    instrs: list[tuple[int, int, int, int, float]] = []
    w_idx = 0
    path_counts: dict[int, int] = {}
    for l1, _ in off1:
        for l2, _ in off2:
            for idx3, (l3, _) in enumerate(off3):
                if abs(l1 - l2) <= l3 <= l1 + l2:
                    path_counts[idx3] = path_counts.get(idx3, 0) + 1

    for l1, o1 in off1:
        for l2, o2 in off2:
            for idx3, (l3, o3) in enumerate(off3):
                if abs(l1 - l2) <= l3 <= l1 + l2:
                    cg = o3_clebsch_gordan(l1, l2, l3)
                    norm = 1.0 / math.sqrt(float(path_counts[idx3]))
                    for i in range(2 * l1 + 1):
                        for j in range(2 * l2 + 1):
                            for k in range(2 * l3 + 1):
                                val = float(cg[i, j, k]) * norm
                                if abs(val) > 1e-12:
                                    instrs.append((o1 + i, o2 + j, o3 + k, w_idx, val))
                    w_idx += 1

    return SegmentedTensorProduct(
        l1=l1_tot,
        l2=l2_tot,
        l3=l3_tot,
        n_weights=max(w_idx, 1),
        instructions=tuple(instrs),
        per_edge_weight=per_edge_weight,
        name=name,
    )
