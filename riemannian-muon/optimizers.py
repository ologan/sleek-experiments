# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified 6-optimizer zero-PyTorch Blackwell Spectral & Riemannian Optimizer Suite.

All six optimizers subclass Sleek's public ``sleek.autograd.StaticArenaOptimizer`` for static
16-byte-aligned arena ownership, zero dynamic allocations during ``step()``, device-side
``set_lr()`` & global L2 ``max_grad_norm`` clipping, zero-pickle ``state_dict()``/``load_state_dict()``
checkpointing, pure-CPU ``Trainer.plan_memory()`` integration, and single-``CUDAGraph`` capture:

1. ``MuonNS`` — Vanilla Newton-Schulz Muon (fixed Keller Jordan quintic ``(3.4445, -4.7750, 2.0315)``).
2. ``PolarExpressMuon`` — *The Polar Express* (Amsel et al., ICLR 2026, ``arXiv:2505.16932``)
   per-iteration minimax Remez quintic schedule.
3. ``GramNSMuon`` — *Gram Newton-Schulz* (Zhang, Amsel, Chen & Dao, Mar 2026) iterating in the
   smaller symmetric ``r x r`` Gram space with periodic Gram-restarting for BF16 stability.
4. ``IMuon`` — *iMuon* (Li et al., NeurIPS 2026, ``arXiv:2605.09238``) intrinsic Stiefel manifold
   closed-form spectral update ``xi* = -W msign(skew(W^T M)) - msign((I - W W^T) M)`` + Polar/Cayley
   retraction.
5. ``Skewon`` — *Skewon* (Solonko, Molozhavenko & Rakhuba, Aug 2026, ``arXiv:2608.06218``) exact
   closed-form skew-symmetric Stiefel LMO ``Y = -msign(skew(M W^T))`` + inversion-free closed-form
   Cayley/geodesic retraction.
6. ``Mano`` — *Mano* (Gu & Xie, Jan 2026, ``arXiv:2601.23000``) Oblique-manifold column-wise
   tangent projection + unit-sphere retraction in a single fused pure-PTX kernel (zero GEMMs).

Strictly PyTorch-free (``SLEEK_DSL_BLOCK=torch`` clean, zero ``sleek._*`` private imports).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import sleek
import sleek.autograd as ag
from sleek.arena import Arena, Layout
from sleek.ptx import resolve_target
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

from oracle import (
    VANILLA_MUON_COEFFS,
    bf16_round,
    gram_newton_schulz_polar,
    mano_oblique_step_f64,
    newton_schulz_polar,
    polar_express_paper_schedule,
    polar_express_schedule,
    stiefel_cayley_retract_f64,
)
from ptx_spectral import (
    compile_all_spectral_kernels,
    launch_frob_normalize,
    launch_identity_init,
    launch_linear_combine3,
    launch_mano_oblique_step,
    launch_momentum_ema,
    launch_param_step,
    launch_poly_apply_gemm,
    launch_skewon_cayley_step,
    launch_skewon_skew_gwt,
    launch_stiefel_sym_skew_wtg,
    launch_sym_gram,
    launch_sym_poly_quad,
    launch_transpose_2d,
)

__all__ = [
    "ALL_OPTIMIZER_CLASSES",
    "TAYLOR_QUINTIC_COEFFS",
    "GramNSMuon",
    "IMuon",
    "Mano",
    "MuonNS",
    "PolarExpressMuon",
    "Skewon",
    "make_optimizer",
]

# Exact 5th-order local Taylor quintic for near-orthonormal Stiefel polar retraction (converges to 1e-15 in 3 steps).
TAYLOR_QUINTIC_COEFFS: tuple[float, float, float] = (1.875, -1.25, 0.375)


def _dtype_bytes(dt_name: str) -> int:
    s = str(dt_name).strip().lower()
    if s in ("bfloat16", "bf16", "float16", "f16", "uint16", "int16"):
        return 2
    if s in ("float64", "f64", "int64", "uint64"):
        return 8
    return 4


def _sleek_dtype_from_name(dt_name: str) -> Any:
    s = str(dt_name).strip().lower()
    if s in ("bfloat16", "bf16"):
        return sleek.bfloat16
    if s in ("float32", "f32"):
        return sleek.float32
    raise ValueError(f"GPU spectral optimizers support bfloat16/float32 parameters, got {dt_name!r}")


def _np_read_f64(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return bf16_u16_to_f32(arr).astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def _np_write_back(dst: np.ndarray, val: np.ndarray) -> None:
    if dst.dtype == np.uint16:
        dst[...] = f32_to_bf16_u16(np.ascontiguousarray(val, dtype=np.float32))
    else:
        dst[...] = np.asarray(val, dtype=dst.dtype)


def _is_matrix_param(shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and int(shape[0]) >= 2 and int(shape[1]) >= 2


def _taylor_polar_retract_np(
    w_cand: np.ndarray,
    *,
    upper_bound: float,
    retract_steps: int,
    emulate_bf16: bool,
) -> np.ndarray:
    """Fast 5th-order Taylor quintic polar retraction for near-orthonormal Stiefel candidates."""
    wf = np.asarray(w_cand, dtype=np.float32 if emulate_bf16 else np.float64)
    transposed = wf.shape[0] > wf.shape[1]
    if transposed:
        wf = np.ascontiguousarray(wf.T)
    z = wf / float(max(1.0, upper_bound))
    if emulate_bf16:
        z = bf16_round(z)
    a, b, c = TAYLOR_QUINTIC_COEFFS
    for _ in range(int(retract_steps)):
        if emulate_bf16:
            g = bf16_round(z @ z.T)
            g2 = bf16_round(g @ g)
            bm = bf16_round(np.float32(b) * g + np.float32(c) * g2)
            z = bf16_round(np.float32(a) * z + bm @ z)
        else:
            g = z @ z.T
            g2 = g @ g
            z = a * z + (b * g + c * g2) @ z
    if transposed:
        z = np.ascontiguousarray(z.T)
    return z


class _SpectralArenaOptimizerBase(ag.StaticArenaOptimizer):
    """Shared static-arena, single-``CUDAGraph``-capturable base for all 6 spectral/manifold optimizers."""

    optimizer_family: str = "spectral"
    needs_matrix_scratch: bool = True
    needs_skew_m_scratch: bool = False
    needs_stiefel_scratch: bool = False

    def __init__(
        self,
        params: dict[str, Any],
        *,
        name: str,
        lr: float = 2e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        nesterov: bool = False,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        if not (0.0 <= float(momentum) < 1.0):
            raise ValueError(f"{name}: momentum must be in [0, 1), got {momentum}")
        self._init_base(
            params,
            name=name,
            lr=lr,
            betas=(float(momentum), 0.999),
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.emulate_bf16 = bool(emulate_bf16)

        if self.is_numpy:
            self.target = target or "cpu"
        else:
            self.target = str(resolve_target(target))

        self._param_specs: dict[str, tuple[tuple[int, ...], str]] = {
            nm: (tuple(int(d) for d in p.shape), str(p.dtype.name)) for nm, p in self.params.items()
        }
        self._work_dt: str = self._resolve_work_dtype()
        self.m_arena: Arena | None = None
        self.ws_arena: Arena | None = None
        self.aux_f32_arena: Arena | None = None
        self._np_m: dict[str, np.ndarray] = {}

        if self.is_numpy:
            for nm, p in self.params.items():
                self._np_m[nm] = np.zeros(p.shape, dtype=np.float64)
            self.state_bytes = self._compute_state_bytes(self._param_specs, max_grad_norm=self.max_grad_norm)
            return

        # GPU path: allocate static 16-byte-aligned momentum arena + shared scratch arena + scalar arena
        work_sleek_dt = _sleek_dtype_from_name(self._work_dt)
        m_items = [(nm, (int(p.numel()),)) for nm, p in self.params.items()]
        m_layout = Layout([("m", m_items)], align=16)
        self.m_arena = Arena(
            m_layout,
            {"m": work_sleek_dt},
            device="cuda",
            locality_domain=self.locality_domain,
        )
        self.m_arena.storage("m").fill_(0.0)

        ws_items = self._workspace_layout_items(self._param_specs)
        if ws_items:
            ws_layout = Layout([("ws", ws_items)], align=16)
            self.ws_arena = Arena(
                ws_layout,
                {"ws": work_sleek_dt},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self.ws_arena.storage("ws").fill_(0.0)

        max_rows = self._max_frob_rows(self._param_specs)
        if max_rows > 0:
            aux_layout = Layout([("aux", [("row_sq", (max_rows,)), ("inv_norm", (1,))])], align=16)
            self.aux_f32_arena = Arena(
                aux_layout,
                {"f32": sleek.float32},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self.aux_f32_arena.storage("f32").fill_(0.0)

        self._init_gpu_scalars(alloc_step_u32=True)
        self.state_bytes = self._compute_state_bytes(self._param_specs, max_grad_norm=self.max_grad_norm)

    def _resolve_work_dtype(self) -> str:
        dts = {dt for (_sh, dt) in self._param_specs.values()}
        if not self.is_numpy and len(dts) > 1:
            raise TypeError(f"{type(self).__name__}: all CUDA parameters must share one dtype, got {sorted(dts)}")
        first_dt = next(iter(dts))
        if first_dt in ("bfloat16", "bf16", "uint16"):
            return "bfloat16"
        return "float32"

    @classmethod
    def _max_frob_rows(cls, param_specs: dict[str, tuple[tuple[int, ...], str]]) -> int:
        if not cls.needs_matrix_scratch:
            return 0
        mx = 0
        for sh, _dt in param_specs.values():
            if _is_matrix_param(sh):
                mx = max(mx, int(sh[0]), int(sh[1]))
        return mx

    @classmethod
    def _workspace_layout_items(
        cls,
        param_specs: dict[str, tuple[tuple[int, ...], str]],
    ) -> list[tuple[str, tuple[int, ...]]]:
        if not cls.needs_matrix_scratch:
            return []
        max_elems = 0
        max_r = 0
        max_m = 0
        for sh, _dt in param_specs.values():
            if _is_matrix_param(sh):
                m, n = int(sh[0]), int(sh[1])
                max_elems = max(max_elems, m * n)
                max_r = max(max_r, min(m, n))
                max_m = max(max_m, max(m, n))
        if max_elems == 0:
            return []
        r2 = max_r * max_r
        items: list[tuple[str, tuple[int, ...]]] = [
            ("x0", (max_elems,)),
            ("x1", (max_elems,)),
            ("x2", (max_elems,)),
            ("g_sym", (r2,)),
            ("b_sym", (r2,)),
            ("q_acc", (r2,)),
            ("r_next", (r2,)),
        ]
        if cls.needs_stiefel_scratch:
            items.extend(
                [
                    ("st_sym", (r2,)),
                    ("st_skew", (r2,)),
                    ("st_wtg", (r2,)),
                    ("horiz", (max_elems,)),
                    ("xi", (max_elems,)),
                ]
            )
        if cls.needs_skew_m_scratch:
            m2 = max_m * max_m
            items.extend(
                [
                    ("skew_a", (m2,)),
                    ("skew_b", (m2,)),
                    ("skew_g", (m2,)),
                    ("skew_q", (m2,)),
                    ("yw", (max_elems,)),
                    ("y2w", (max_elems,)),
                ]
            )
        return items

    @classmethod
    def _compute_state_bytes(
        cls,
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
    ) -> int:
        first_dt = next(iter(param_specs.values()))[1]
        eb = _dtype_bytes(first_dt)
        m_items = [(nm, (int(math.prod(sh)) if sh else 1,)) for nm, (sh, _dt) in param_specs.items()]
        m_layout = Layout([("m", m_items)], align=16)
        total = int(m_layout.total) * eb

        ws_items = cls._workspace_layout_items(param_specs)
        if ws_items:
            ws_layout = Layout([("ws", ws_items)], align=16)
            total += int(ws_layout.total) * eb

        max_rows = cls._max_frob_rows(param_specs)
        if max_rows > 0:
            aux_layout = Layout([("aux", [("row_sq", (max_rows,)), ("inv_norm", (1,))])], align=16)
            total += int(aux_layout.total) * 4

        total += ag.StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
            param_specs,
            max_grad_norm=max_grad_norm,
            has_step_u32=True,
        )
        return total

    @classmethod
    def estimate_state_bytes(
        cls,
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
    ) -> int:
        """Exact GPU optimizer state + shared static scratch bytes (for ``Trainer.plan_memory``)."""
        return cls._compute_state_bytes(param_specs, max_grad_norm=max_grad_norm)

    @staticmethod
    def precompile_kernels(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str | None = None,
        max_grad_norm: float | None = None,
        allow_spill: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all pure-PTX 8.8 spectral kernels & shared clip/tick cubins on CPU ($0.00)."""
        eff_target = str(resolve_target(target))
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        ag.StaticArenaOptimizer.precompile_shared_kernels(
            cache,
            param_specs,
            g_specs,
            target=eff_target,
            max_grad_norm=max_grad_norm,
            use_u32_tick=True,
            allow_spill=allow_spill,
        )
        dts = tuple(
            sorted(
                {
                    "bfloat16" if dt in ("bfloat16", "bf16") else "float32"
                    for (_sh, dt) in param_specs.values()
                }
            )
        )
        for rec in compile_all_spectral_kernels(
            targets=(eff_target,),
            dtypes=dts,
            allow_spill=allow_spill,
            include_bytes=True,
        ):
            cache[("ptx_spectral", eff_target, rec["name"])] = rec
        return cache

    def explain(self) -> str:
        """Human-readable summary of optimizer geometry, schedule, and static arena byte budget."""
        fp32_adamw = max(1, self.total_params * 12)
        ratio = float(fp32_adamw) / float(max(1, self.state_bytes))
        return (
            f"{type(self).__name__}(family={self.optimizer_family!r}, params={len(self.param_names)}, "
            f"elems={self.total_params:,}, lr={self.lr:g}, momentum={self.momentum:g}, "
            f"wd={self.weight_decay:g}, target={self.target!r})\n"
            f"  static_arena    : {self.state_bytes:,} B ({self.state_bytes / (1 << 20):.3f} MiB, "
            f"{self.bytes_per_param:.3f} B/param vs 12.000 B/param FP32-master AdamW -> {ratio:.2f}x smaller)"
        )

    def _gpu_run_ns_polar_on_buf(
        self,
        ops: list[Callable[[], None]],
        *,
        in_buf: Any,
        out_buf: Any,
        rows: int,
        cols: int,
        coeffs: tuple[tuple[float, float, float], ...],
        safety_factor: float,
        g_buf: Any,
        b_buf: Any,
        tmp_buf: Any,
    ) -> None:
        """Append zero-allocation PTX launch closures for quintic NS / Polar Express on ``[rows, cols]`` (``rows <= cols``)."""
        tgt = self.target
        row_sq = self.aux_f32_arena.view("f32", "row_sq")  # type: ignore[union-attr]
        inv_norm = self.aux_f32_arena.view("f32", "inv_norm")  # type: ignore[union-attr]

        ops.append(
            lambda _x=in_buf, _y=out_buf, _rs=row_sq, _iv=inv_norm, _r=rows, _c=cols, _sf=safety_factor: (
                launch_frob_normalize(
                    _x, _y, _rs, _iv, rows=_r, cols=_c, safety_factor=_sf, eps=self.eps, target=tgt
                )
            )
        )
        cur, nxt = out_buf, tmp_buf
        for a, b, c in coeffs:
            ops.append(lambda _x=cur, _g=g_buf, _r=rows, _c=cols: launch_sym_gram(_x, _g, m=_r, k=_c, target=tgt))
            ops.append(
                lambda _g=g_buf, _b=b_buf, _r=rows, _bv=b, _cv=c: launch_sym_poly_quad(
                    _g, _b, m=_r, b=_bv, c=_cv, target=tgt
                )
            )
            ops.append(
                lambda _b=b_buf, _x=cur, _y=nxt, _r=rows, _c=cols, _av=a: launch_poly_apply_gemm(
                    _b, _x, _x, _y, m=_r, n=_c, k=_r, a=_av, beta=1.0, target=tgt
                )
            )
            cur, nxt = nxt, cur
        if cur is not out_buf:
            numel = rows * cols
            ops.append(
                lambda _src=cur, _dst=out_buf, _n=numel: launch_linear_combine3(
                    _src, _src, _src, _dst, numel=_n, c0=1.0, c1=0.0, c2=0.0, target=tgt
                )
            )

    def _gpu_run_taylor_retract(
        self,
        ops: list[Callable[[], None]],
        *,
        w_cand: Any,
        w_dst: Any,
        rows: int,
        cols: int,
        upper_bound: float,
        retract_steps: int,
    ) -> None:
        """Append zero-allocation PTX closures for 5th-order Taylor quintic Stiefel retraction."""
        tgt = self.target
        assert self.ws_arena is not None
        x1 = self.ws_arena.view("ws", "x1")
        x2 = self.ws_arena.view("ws", "x2")
        g_sym = self.ws_arena.view("ws", "g_sym")
        b_sym = self.ws_arena.view("ws", "b_sym")
        numel = rows * cols
        transposed = rows > cols
        r, d = (cols, rows) if transposed else (rows, cols)

        inv_ub = 1.0 / float(max(1.0, upper_bound))
        if transposed:
            ops.append(lambda _in=w_cand, _o=x1, _m=rows, _n=cols: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
            ops.append(
                lambda _a=x1, _n=numel, _s=inv_ub: launch_linear_combine3(
                    _a, _a, _a, _a, numel=_n, c0=_s, c1=0.0, c2=0.0, target=tgt
                )
            )
            cur, nxt = x1, x2
        else:
            ops.append(
                lambda _a=w_cand, _o=x1, _n=numel, _s=inv_ub: launch_linear_combine3(
                    _a, _a, _a, _o, numel=_n, c0=_s, c1=0.0, c2=0.0, target=tgt
                )
            )
            cur, nxt = x1, x2

        a, b, c = TAYLOR_QUINTIC_COEFFS
        for _ in range(int(retract_steps)):
            ops.append(lambda _x=cur, _g=g_sym, _r=r, _d=d: launch_sym_gram(_x, _g, m=_r, k=_d, target=tgt))
            ops.append(lambda _g=g_sym, _b=b_sym, _r=r: launch_sym_poly_quad(_g, _b, m=_r, b=b, c=c, target=tgt))
            ops.append(
                lambda _b=b_sym, _x=cur, _y=nxt, _r=r, _d=d: launch_poly_apply_gemm(
                    _b, _x, _x, _y, m=_r, n=_d, k=_r, a=a, beta=1.0, target=tgt
                )
            )
            cur, nxt = nxt, cur

        if transposed:
            ops.append(lambda _in=cur, _o=w_dst, _m=r, _n=d: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
        else:
            ops.append(
                lambda _s=cur, _d=w_dst, _n=numel: launch_linear_combine3(
                    _s, _s, _s, _d, numel=_n, c0=1.0, c1=0.0, c2=0.0, target=tgt
                )
            )

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        raise NotImplementedError

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        raise NotImplementedError

    def _step_1d_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        p64 = _np_read_f64(param)
        g64 = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        m[...] = self.momentum * m + (1.0 - self.momentum) * g64
        upd = (1.0 - self.momentum) * g64 + self.momentum * m if self.nesterov else m
        p_new = (1.0 - self.lr * self.weight_decay) * p64 - self.lr * upd
        _np_write_back(param, p_new)

    def _build_1d_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None
        m_view = self.m_arena.view("m", name)
        x0 = self.ws_arena.view("ws", "x0") if self.ws_arena is not None else m_view
        numel = int(param.numel())
        return [
            lambda _m=m_view, _g=grad, _x0=x0, _cs=self._s_clip_scale, _n=numel: launch_momentum_ema(
                _m, _g, _x0, _cs, numel=_n, beta=self.momentum, nesterov=self.nesterov, target=tgt
            ),
            lambda _w=param, _u=x0, _lr=self._s_lr, _n=numel: launch_param_step(
                _w, _u, _w, _lr, numel=_n, weight_decay=self.weight_decay, update_scale=-1.0, target=tgt
            ),
        ]

    def prepare(self, grads: dict[str, Any]) -> None:
        """Compile and pre-bind all pure-PTX 8.8 GPU launch handles (zero allocs inside ``CUDAGraph``)."""
        if self.is_numpy:
            return
        gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
        if gkey == self._bound_key and self._bound_tick is not None:
            return
        self._bound_clip_ops = self._build_clip_ops(grads, target=self.target)
        self._bound_tick = self._build_tick_u32_callable(target=self.target)
        ops: list[Callable[[], None]] = []
        for nm in self.param_names:
            p = self.params[nm]
            g = grads[nm]
            if _is_matrix_param(tuple(int(d) for d in p.shape)):
                ops.extend(self._build_param_gpu_ops(nm, p, g))
            else:
                ops.extend(self._build_1d_gpu_ops(nm, p, g))
        self._bound_updates = ops
        self._bound_key = gkey

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one optimizer step in-place across all managed parameters (``CUDAGraph``-safe)."""
        if lr is not None:
            self.set_lr(float(lr))

        if self.is_numpy:
            clip_scale = self._compute_np_clip_scale(grads, dtype=np.float64)
            self.step_count += 1
            for nm in self.param_names:
                p = self.params[nm]
                g = grads[nm]
                if _is_matrix_param(tuple(int(d) for d in p.shape)):
                    self._step_param_numpy(nm, p, g, clip_scale)
                else:
                    self._step_1d_numpy(nm, p, g, clip_scale)
            return

        self.prepare(grads)
        self._launch_clip_ops()
        self._bound_tick()
        for fn in self._bound_updates:
            fn()
        self.step_count += 1

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize optimizer state into a flat dict of pure NumPy arrays (zero pickle)."""
        if self.is_numpy:
            out: dict[str, np.ndarray] = {
                "step_count": np.array([self.step_count], dtype=np.int64),
                "lr": np.array([self.lr], dtype=np.float32),
                "grad_norm": np.array([self._last_np_grad_norm], dtype=np.float32),
            }
            for nm in self.param_names:
                out[f"m.{nm}"] = self._np_m[nm].copy()
            return out

        out = self._gpu_scalar_state_dict()
        assert self.m_arena is not None
        for nm in self.param_names:
            v = self.m_arena.view("m", nm)
            if str(v.dtype.name) == "bfloat16":
                out[f"m.{nm}"] = bf16_u16_to_f32(v.view(sleek.uint16).cpu().numpy()).reshape(self.params[nm].shape)
            else:
                out[f"m.{nm}"] = v.cpu().numpy().reshape(self.params[nm].shape)
        return out

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore optimizer state in-place (preserving ``CUDAGraph`` static arena pointer bindings)."""
        step_val = int(np.asarray(state["step_count"]).reshape(-1)[0])
        lr_val = float(np.asarray(state["lr"]).reshape(-1)[0]) if "lr" in state else self.lr
        self.step_count = step_val
        self.lr = lr_val
        if self.is_numpy:
            if "grad_norm" in state:
                self._last_np_grad_norm = float(np.asarray(state["grad_norm"]).reshape(-1)[0])
            for nm in self.param_names:
                self._np_m[nm][...] = np.asarray(state[f"m.{nm}"], dtype=np.float64).reshape(self.params[nm].shape)
            return

        self._load_gpu_scalar_state(state, step_val=step_val, lr_val=lr_val)
        assert self.m_arena is not None
        for nm in self.param_names:
            v = self.m_arena.view("m", nm)
            arr = np.ascontiguousarray(state[f"m.{nm}"], dtype=np.float32).reshape(-1)
            if str(v.dtype.name) == "bfloat16":
                u16 = f32_to_bf16_u16(arr)
                v.view(sleek.uint16).copy_(sleek.from_numpy(u16).to("cuda"))
            else:
                v.copy_(sleek.from_numpy(arr).to("cuda"))


# ---------------------------------------------------------------------------
# 1. Vanilla Newton-Schulz Muon (MuonNS)
# ---------------------------------------------------------------------------


class MuonNS(_SpectralArenaOptimizerBase):
    """Vanilla quintic Newton-Schulz Muon using fixed Keller Jordan coefficients ``(3.4445, -4.7750, 2.0315)``."""

    optimizer_family = "euclidean_spectral_vanilla_ns"

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 2e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        nesterov: bool = True,
        scale_by_shape: bool = True,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        self.ns_steps = int(ns_steps)
        self.scale_by_shape = bool(scale_by_shape)
        self.coeffs: tuple[tuple[float, float, float], ...] = tuple(VANILLA_MUON_COEFFS for _ in range(self.ns_steps))
        self.safety_factor: float = 1.0
        super().__init__(
            params,
            name="MuonNS",
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            max_grad_norm=max_grad_norm,
            nesterov=nesterov,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )

    def _shape_scale(self, rows: int, cols: int) -> float:
        return math.sqrt(max(1.0, float(rows) / float(cols))) if self.scale_by_shape else 1.0

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        p64 = _np_read_f64(param)
        g64 = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        m[...] = self.momentum * m + (1.0 - self.momentum) * g64
        x0 = (1.0 - self.momentum) * g64 + self.momentum * m if self.nesterov else m
        u = newton_schulz_polar(
            x0,
            self.coeffs,
            safety_factor=self.safety_factor,
            eps=self.eps,
            emulate_bf16=self.emulate_bf16,
        )
        scale = self._shape_scale(param.shape[0], param.shape[1])
        p_new = (1.0 - self.lr * self.weight_decay) * p64 - (self.lr * scale) * np.asarray(u, dtype=np.float64)
        _np_write_back(param, p_new)

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None and self.ws_arena is not None
        rows, cols = int(param.shape[0]), int(param.shape[1])
        numel = rows * cols
        transposed = rows > cols
        r, d = (cols, rows) if transposed else (rows, cols)

        m_view = self.m_arena.view("m", name)
        x0 = self.ws_arena.view("ws", "x0")
        x1 = self.ws_arena.view("ws", "x1")
        x2 = self.ws_arena.view("ws", "x2")
        g_sym = self.ws_arena.view("ws", "g_sym")
        b_sym = self.ws_arena.view("ws", "b_sym")

        ops: list[Callable[[], None]] = [
            lambda _m=m_view, _g=grad, _x0=x0, _cs=self._s_clip_scale, _n=numel: launch_momentum_ema(
                _m, _g, _x0, _cs, numel=_n, beta=self.momentum, nesterov=self.nesterov, target=tgt
            )
        ]
        if transposed:
            ops.append(lambda _in=x0, _o=x2, _m=rows, _n=cols: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
            ns_in, ns_out, ns_tmp = x2, x1, x0
        else:
            ns_in, ns_out, ns_tmp = x0, x1, x2

        self._gpu_run_ns_polar_on_buf(
            ops,
            in_buf=ns_in,
            out_buf=ns_out,
            rows=r,
            cols=d,
            coeffs=self.coeffs,
            safety_factor=self.safety_factor,
            g_buf=g_sym,
            b_buf=b_sym,
            tmp_buf=ns_tmp,
        )
        u_buf = ns_out
        if transposed:
            ops.append(lambda _in=ns_out, _o=ns_in, _m=r, _n=d: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
            u_buf = ns_in

        uscale = -self._shape_scale(rows, cols)
        ops.append(
            lambda _w=param, _u=u_buf, _lr=self._s_lr, _n=numel, _us=uscale: launch_param_step(
                _w, _u, _w, _lr, numel=_n, weight_decay=self.weight_decay, update_scale=_us, target=tgt
            )
        )
        return ops


# ---------------------------------------------------------------------------
# 2. Polar Express Muon (ICLR 2026, arXiv:2505.16932)
# ---------------------------------------------------------------------------


class PolarExpressMuon(MuonNS):
    """*The Polar Express* (Amsel et al., ICLR 2026, ``arXiv:2505.16932``) minimax quintic Muon optimizer."""

    optimizer_family = "euclidean_spectral_polar_express"

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 2e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        lower_bound: float | None = None,
        safety_factor: float = 1.01,
        use_paper_table: bool = False,
        nesterov: bool = True,
        scale_by_shape: bool = True,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            scale_by_shape=scale_by_shape,
            eps=eps,
            max_grad_norm=max_grad_norm,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )
        self.lower_bound = lower_bound
        self.safety_factor = float(safety_factor)
        self.use_paper_table = bool(use_paper_table)
        self.coeffs = (
            polar_express_paper_schedule(self.ns_steps, safety_factor=self.safety_factor)
            if self.use_paper_table
            else polar_express_schedule(
                self.ns_steps,
                lower_bound=self.lower_bound,
                safety_factor=self.safety_factor,
            )
        )


# ---------------------------------------------------------------------------
# 3. Stabilized Gram Newton-Schulz Muon (Dao AI Lab, Mar 2026)
# ---------------------------------------------------------------------------


class GramNSMuon(_SpectralArenaOptimizerBase):
    """*Gram Newton-Schulz* (Zhang, Amsel, Chen & Dao, Mar 2026) with periodic Gram-restarting."""

    optimizer_family = "euclidean_spectral_gram_ns"

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 2e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        restart_steps: tuple[int, ...] | None = None,
        schedule: str = "polar_express",
        lower_bound: float | None = None,
        safety_factor: float = 1.01,
        nesterov: bool = True,
        scale_by_shape: bool = True,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        self.ns_steps = int(ns_steps)
        self.restart_steps = (
            ((2,) if self.ns_steps >= 4 else ()) if restart_steps is None else tuple(int(s) for s in restart_steps)
        )
        self.schedule = str(schedule)
        self.scale_by_shape = bool(scale_by_shape)
        self.safety_factor = float(safety_factor) if self.schedule == "polar_express" else 1.0
        if self.schedule == "polar_express":
            self.coeffs = polar_express_schedule(
                self.ns_steps,
                lower_bound=lower_bound,
                safety_factor=self.safety_factor,
            )
        elif self.schedule == "vanilla":
            self.coeffs = tuple(VANILLA_MUON_COEFFS for _ in range(self.ns_steps))
        else:
            raise ValueError(f"GramNSMuon schedule must be 'polar_express' or 'vanilla', got {schedule!r}")
        super().__init__(
            params,
            name="GramNSMuon",
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            max_grad_norm=max_grad_norm,
            nesterov=nesterov,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )

    def _shape_scale(self, rows: int, cols: int) -> float:
        return math.sqrt(max(1.0, float(rows) / float(cols))) if self.scale_by_shape else 1.0

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        p64 = _np_read_f64(param)
        g64 = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        m[...] = self.momentum * m + (1.0 - self.momentum) * g64
        x0 = (1.0 - self.momentum) * g64 + self.momentum * m if self.nesterov else m
        u = gram_newton_schulz_polar(
            x0,
            self.coeffs,
            restart_steps=self.restart_steps,
            safety_factor=self.safety_factor,
            eps=self.eps,
            emulate_bf16=self.emulate_bf16,
        )
        scale = self._shape_scale(param.shape[0], param.shape[1])
        p_new = (1.0 - self.lr * self.weight_decay) * p64 - (self.lr * scale) * np.asarray(u, dtype=np.float64)
        _np_write_back(param, p_new)

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None and self.ws_arena is not None and self.aux_f32_arena is not None
        rows, cols = int(param.shape[0]), int(param.shape[1])
        numel = rows * cols
        transposed = rows > cols
        r, d = (cols, rows) if transposed else (rows, cols)

        m_view = self.m_arena.view("m", name)
        x0 = self.ws_arena.view("ws", "x0")
        x1 = self.ws_arena.view("ws", "x1")
        x2 = self.ws_arena.view("ws", "x2")
        r_cur = self.ws_arena.view("ws", "g_sym")
        z_sym = self.ws_arena.view("ws", "b_sym")
        q_acc = self.ws_arena.view("ws", "q_acc")
        r_tmp = self.ws_arena.view("ws", "r_next")
        row_sq = self.aux_f32_arena.view("f32", "row_sq")
        inv_norm = self.aux_f32_arena.view("f32", "inv_norm")

        ops: list[Callable[[], None]] = [
            lambda _m=m_view, _g=grad, _x0=x0, _cs=self._s_clip_scale, _n=numel: launch_momentum_ema(
                _m, _g, _x0, _cs, numel=_n, beta=self.momentum, nesterov=self.nesterov, target=tgt
            )
        ]
        if transposed:
            ops.append(lambda _in=x0, _o=x2, _m=rows, _n=cols: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
            frob_in, x_base, x_swap = x2, x1, x0
        else:
            frob_in, x_base, x_swap = x0, x1, x2

        # Normalize & initialize R_0 = X X^T, Q_0 = I_r
        ops.append(
            lambda _x=frob_in, _y=x_base, _rs=row_sq, _iv=inv_norm, _r=r, _d=d: launch_frob_normalize(
                _x, _y, _rs, _iv, rows=_r, cols=_d, safety_factor=self.safety_factor, eps=self.eps, target=tgt
            )
        )
        ops.append(lambda _x=x_base, _rc=r_cur, _r=r, _d=d: launch_sym_gram(_x, _rc, m=_r, k=_d, target=tgt))
        ops.append(lambda _q=q_acc, _r=r: launch_identity_init(_q, m=_r, target=tgt))

        restarts = set(self.restart_steps)
        n_steps = len(self.coeffs)
        for step_idx, (a, b, c) in enumerate(self.coeffs):
            if step_idx in restarts and step_idx > 0:
                ops.append(
                    lambda _q=q_acc, _xb=x_base, _xs=x_swap, _r=r, _d=d: launch_poly_apply_gemm(
                        _q, _xb, _xb, _xs, m=_r, n=_d, k=_r, a=0.0, beta=1.0, target=tgt
                    )
                )
                x_base, x_swap = x_swap, x_base
                ops.append(lambda _x=x_base, _rc=r_cur, _r=r, _d=d: launch_sym_gram(_x, _rc, m=_r, k=_d, target=tgt))
                ops.append(lambda _q=q_acc, _r=r: launch_identity_init(_q, m=_r, target=tgt))

            ops.append(
                lambda _rc=r_cur, _z=z_sym, _r=r, _bv=b, _cv=c: launch_sym_poly_quad(
                    _rc, _z, m=_r, b=_bv, c=_cv, target=tgt
                )
            )
            ops.append(
                lambda _z=z_sym, _q=q_acc, _rt=r_tmp, _r=r, _av=a: launch_poly_apply_gemm(
                    _z, _q, _q, _rt, m=_r, n=_r, k=_r, a=_av, beta=1.0, target=tgt
                )
            )
            q_acc, r_tmp = r_tmp, q_acc
            if step_idx < n_steps - 1:
                ops.append(
                    lambda _z=z_sym, _rc=r_cur, _rt=r_tmp, _r=r, _av=a: launch_poly_apply_gemm(
                        _z, _rc, _rc, _rt, m=_r, n=_r, k=_r, a=_av, beta=1.0, target=tgt
                    )
                )
                ops.append(
                    lambda _z=z_sym, _rt=r_tmp, _rc=r_cur, _r=r, _av=a: launch_poly_apply_gemm(
                        _z, _rt, _rt, _rc, m=_r, n=_r, k=_r, a=_av, beta=1.0, target=tgt
                    )
                )

        # Finalize U = Q_final @ X_base
        ops.append(
            lambda _q=q_acc, _xb=x_base, _xs=x_swap, _r=r, _d=d: launch_poly_apply_gemm(
                _q, _xb, _xb, _xs, m=_r, n=_d, k=_r, a=0.0, beta=1.0, target=tgt
            )
        )
        u_buf = x_swap
        if transposed:
            ops.append(lambda _in=x_swap, _o=x_base, _m=r, _n=d: launch_transpose_2d(_in, _o, rows=_m, cols=_n, target=tgt))
            u_buf = x_base

        uscale = -self._shape_scale(rows, cols)
        ops.append(
            lambda _w=param, _u=u_buf, _lr=self._s_lr, _n=numel, _us=uscale: launch_param_step(
                _w, _u, _w, _lr, numel=_n, weight_decay=self.weight_decay, update_scale=_us, target=tgt
            )
        )
        return ops


# ---------------------------------------------------------------------------
# 4. iMuon — Intrinsic Spectral Optimization on Stiefel Manifold (NeurIPS 2026)
# ---------------------------------------------------------------------------


class IMuon(_SpectralArenaOptimizerBase):
    """*iMuon* (Li et al., NeurIPS 2026, ``arXiv:2605.09238``) intrinsic Stiefel manifold optimizer.

    Computes the closed-form intrinsic Riemannian LMO descent direction:
        ``xi* = -W @ msign(skew(W^T M)) - msign((I - W W^T) M) in T_W St(m, n)``
    followed by either 5th-order Taylor quintic Polar retraction (``retraction="polar"``, default,
    100% pure-PTX GPU-native) or exact Wen-Yin Cayley retraction (``retraction="cayley"``).
    """

    optimizer_family = "riemannian_stiefel_imuon"
    needs_stiefel_scratch = True

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 5e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        retract_steps: int = 4,
        retraction: str = "polar",
        safety_factor: float = 1.01,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        if retraction not in ("polar", "cayley"):
            raise ValueError(f"IMuon retraction must be 'polar' or 'cayley', got {retraction!r}")
        self.ns_steps = int(ns_steps)
        self.retract_steps = int(retract_steps)
        self.retraction = str(retraction)
        self.safety_factor = float(safety_factor)
        self.coeffs = polar_express_schedule(self.ns_steps, safety_factor=self.safety_factor)
        super().__init__(
            params,
            name="IMuon",
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            max_grad_norm=max_grad_norm,
            nesterov=False,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        w = _np_read_f64(param)
        g = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        m[...] = self.momentum * m + (1.0 - self.momentum) * g

        wide = w.shape[0] < w.shape[1]
        wt = w.T if wide else w
        mt = m.T if wide else m

        wt_m = wt.T @ mt
        omega = 0.5 * (wt_m - wt_m.T)
        horiz = mt - wt @ wt_m

        if np.linalg.norm(omega, "fro") > self.eps:
            p_omega = newton_schulz_polar(
                omega, self.coeffs, safety_factor=self.safety_factor, eps=self.eps, emulate_bf16=self.emulate_bf16
            )
            p_omega = 0.5 * (np.asarray(p_omega, dtype=np.float64) - np.asarray(p_omega, dtype=np.float64).T)
        else:
            p_omega = np.zeros_like(omega)

        if np.linalg.norm(horiz, "fro") > self.eps:
            p_horiz = np.asarray(
                newton_schulz_polar(
                    horiz, self.coeffs, safety_factor=self.safety_factor, eps=self.eps, emulate_bf16=self.emulate_bf16
                ),
                dtype=np.float64,
            )
            # Re-orthogonalize numerical leakage against col(W)
            p_horiz = p_horiz - wt @ (wt.T @ p_horiz)
        else:
            p_horiz = np.zeros_like(horiz)

        xi = -(wt @ p_omega + p_horiz)
        if self.retraction == "cayley":
            w_new = stiefel_cayley_retract_f64(wt, xi, self.lr)
        else:
            w_cand = wt + self.lr * xi
            ub = math.sqrt(1.0 + 4.0 * self.lr * self.lr)
            w_new = _taylor_polar_retract_np(
                w_cand, upper_bound=ub, retract_steps=self.retract_steps, emulate_bf16=self.emulate_bf16
            )

        if wide:
            w_new = np.ascontiguousarray(w_new.T)
        _np_write_back(param, w_new)

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None and self.ws_arena is not None
        rows, cols = int(param.shape[0]), int(param.shape[1])
        numel = rows * cols
        if rows < cols:
            raise ValueError(f"IMuon CUDA path expects tall/square Stiefel matrices (rows >= cols), got {(rows, cols)}")

        m_view = self.m_arena.view("m", name)
        x0 = self.ws_arena.view("ws", "x0")
        x1 = self.ws_arena.view("ws", "x1")
        x2 = self.ws_arena.view("ws", "x2")
        g_sym = self.ws_arena.view("ws", "g_sym")
        b_sym = self.ws_arena.view("ws", "b_sym")
        q_acc = self.ws_arena.view("ws", "q_acc")
        r_next = self.ws_arena.view("ws", "r_next")
        st_sym = self.ws_arena.view("ws", "st_sym")
        st_skew = self.ws_arena.view("ws", "st_skew")
        st_wtg = self.ws_arena.view("ws", "st_wtg")
        horiz = self.ws_arena.view("ws", "horiz")
        xi = self.ws_arena.view("ws", "xi")

        ops: list[Callable[[], None]] = [
            # 1. Momentum EMA into x0
            lambda _m=m_view, _g=grad, _x0=x0, _cs=self._s_clip_scale, _n=numel: launch_momentum_ema(
                _m, _g, _x0, _cs, numel=_n, beta=self.momentum, nesterov=False, target=tgt
            ),
            # 2. Fused upper-triangle W^T M -> (S, Omega, W^T M)
            lambda _w=param, _m=x0, _s=st_sym, _sk=st_skew, _p=st_wtg, _r=rows, _c=cols: (
                launch_stiefel_sym_skew_wtg(_w, _m, _s, _sk, _p, m=_r, n=_c, target=tgt)
            ),
            # 3. Horizontal component H = M - W @ (W^T M)
            lambda _w=param, _p=st_wtg, _m=x0, _h=horiz, _r=rows, _c=cols: launch_poly_apply_gemm(
                _w, _p, _m, _h, m=_r, n=_c, k=_c, a=1.0, beta=-1.0, target=tgt
            ),
        ]
        # 4. Polar Express msign(Omega) on [cols, cols] -> q_acc
        self._gpu_run_ns_polar_on_buf(
            ops,
            in_buf=st_skew,
            out_buf=q_acc,
            rows=cols,
            cols=cols,
            coeffs=self.coeffs,
            safety_factor=self.safety_factor,
            g_buf=g_sym,
            b_buf=b_sym,
            tmp_buf=r_next,
        )
        # 5. Polar Express msign(H) on [rows, cols] -> x1 (transpose if tall so small dim is rows)
        if rows > cols:
            ops.append(lambda _h=horiz, _t=x2, _m=rows, _n=cols: launch_transpose_2d(_h, _t, rows=_m, cols=_n, target=tgt))
            self._gpu_run_ns_polar_on_buf(
                ops,
                in_buf=x2,
                out_buf=x1,
                rows=cols,
                cols=rows,
                coeffs=self.coeffs,
                safety_factor=self.safety_factor,
                g_buf=g_sym,
                b_buf=b_sym,
                tmp_buf=x0,
            )
            ops.append(lambda _t=x1, _h=horiz, _m=cols, _n=rows: launch_transpose_2d(_t, _h, rows=_m, cols=_n, target=tgt))
        else:
            self._gpu_run_ns_polar_on_buf(
                ops,
                in_buf=horiz,
                out_buf=x1,
                rows=rows,
                cols=cols,
                coeffs=self.coeffs,
                safety_factor=self.safety_factor,
                g_buf=g_sym,
                b_buf=b_sym,
                tmp_buf=x2,
            )
            ops.append(
                lambda _s=x1, _d=horiz, _n=numel: launch_linear_combine3(
                    _s, _s, _s, _d, numel=_n, c0=1.0, c1=0.0, c2=0.0, target=tgt
                )
            )

        # 6. Combine intrinsic tangent xi = -msign(H) - W @ msign(Omega)
        ops.append(
            lambda _w=param, _po=q_acc, _ph=horiz, _xi=xi, _r=rows, _c=cols: launch_poly_apply_gemm(
                _w, _po, _ph, _xi, m=_r, n=_c, k=_c, a=-1.0, beta=-1.0, target=tgt
            )
        )
        # 7. Candidate W_cand = W + lr * xi into x0 (graph-safe device lr)
        ops.append(
            lambda _w=param, _xi=xi, _wc=x0, _lr=self._s_lr, _n=numel: launch_param_step(
                _w, _xi, _wc, _lr, numel=_n, weight_decay=0.0, update_scale=1.0, target=tgt
            )
        )
        # 8. 5th-order Taylor quintic Polar retraction onto St(rows, cols)
        ub = math.sqrt(1.0 + 4.0 * self.lr * self.lr)
        self._gpu_run_taylor_retract(
            ops,
            w_cand=x0,
            w_dst=param,
            rows=rows,
            cols=cols,
            upper_bound=ub,
            retract_steps=self.retract_steps,
        )
        return ops


# ---------------------------------------------------------------------------
# 5. Skewon — Exact Closed-Form Stiefel Muon (Aug 2026, arXiv:2608.06218)
# ---------------------------------------------------------------------------


class Skewon(_SpectralArenaOptimizerBase):
    """*Skewon* (Solonko, Molozhavenko & Rakhuba, Aug 2026, ``arXiv:2608.06218``) closed-form Stiefel optimizer.

    Maps the Stiefel Muon LMO into skew-symmetric generators ``A = 0.5*(M W^T - W M^T)`` with
    exact closed-form solution ``Y_opt = -msign(A)`` (satisfying ``Y^T = -Y`` and ``Y^3 = -Y``),
    unlocking an inversion-free closed-form Cayley (or geodesic exponential) retraction:
        ``W_new = W + (eta / (1 + eta^2/4)) * (Y W) + ((eta^2/2) / (1 + eta^2/4)) * (Y^2 W)``
    followed by an optional 2-step Taylor quintic polish for finite-iteration BF16 stability.
    """

    optimizer_family = "riemannian_stiefel_skewon"
    needs_skew_m_scratch = True

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 5e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        retraction: str = "cayley",
        polish_steps: int = 2,
        safety_factor: float = 1.01,
        eps: float = 1e-7,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        if retraction not in ("cayley", "geodesic"):
            raise ValueError(f"Skewon retraction must be 'cayley' or 'geodesic', got {retraction!r}")
        self.ns_steps = int(ns_steps)
        self.retraction = str(retraction)
        self.polish_steps = int(polish_steps)
        self.safety_factor = float(safety_factor)
        self.coeffs = polar_express_schedule(self.ns_steps, safety_factor=self.safety_factor)
        super().__init__(
            params,
            name="Skewon",
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            max_grad_norm=max_grad_norm,
            nesterov=False,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        w = _np_read_f64(param)
        g = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        m[...] = self.momentum * m + (1.0 - self.momentum) * g

        wide = w.shape[0] < w.shape[1]
        wt = w.T if wide else w
        mt = m.T if wide else m

        mwt = mt @ wt.T
        a_skew = 0.5 * (mwt - mwt.T)
        if np.linalg.norm(a_skew, "fro") > self.eps:
            y_pos = np.asarray(
                newton_schulz_polar(
                    a_skew, self.coeffs, safety_factor=self.safety_factor, eps=self.eps, emulate_bf16=self.emulate_bf16
                ),
                dtype=np.float64,
            )
            y_skew = -0.5 * (y_pos - y_pos.T)
        else:
            y_skew = np.zeros_like(a_skew)

        yw = y_skew @ wt
        y2w = y_skew @ yw
        eta = self.lr
        if self.retraction == "geodesic":
            c1 = math.sin(eta)
            c2 = 1.0 - math.cos(eta)
        else:
            denom = 1.0 + 0.25 * eta * eta
            c1 = eta / denom
            c2 = (0.5 * eta * eta) / denom
        w_new = wt + c1 * yw + c2 * y2w

        if self.polish_steps > 0:
            w_new = _taylor_polar_retract_np(
                w_new, upper_bound=1.02, retract_steps=self.polish_steps, emulate_bf16=self.emulate_bf16
            )
        if wide:
            w_new = np.ascontiguousarray(w_new.T)
        _np_write_back(param, w_new)

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None and self.ws_arena is not None
        rows, cols = int(param.shape[0]), int(param.shape[1])
        numel = rows * cols
        if rows < cols:
            raise ValueError(f"Skewon CUDA path expects tall/square Stiefel matrices (rows >= cols), got {(rows, cols)}")

        m_view = self.m_arena.view("m", name)
        x0 = self.ws_arena.view("ws", "x0")
        skew_a = self.ws_arena.view("ws", "skew_a")
        skew_b = self.ws_arena.view("ws", "skew_b")
        skew_g = self.ws_arena.view("ws", "skew_g")
        skew_q = self.ws_arena.view("ws", "skew_q")
        yw = self.ws_arena.view("ws", "yw")
        y2w = self.ws_arena.view("ws", "y2w")

        ops: list[Callable[[], None]] = [
            # 1. Momentum EMA into x0
            lambda _m=m_view, _g=grad, _x0=x0, _cs=self._s_clip_scale, _n=numel: launch_momentum_ema(
                _m, _g, _x0, _cs, numel=_n, beta=self.momentum, nesterov=False, target=tgt
            ),
            # 2. Fused upper-triangle skew generator A = 0.5*(M W^T - W M^T)
            lambda _m=x0, _w=param, _a=skew_a, _r=rows, _c=cols: launch_skewon_skew_gwt(
                _m, _w, _a, m=_r, n=_c, target=tgt
            ),
        ]
        # 3. Polar Express msign(A) -> skew_q, then negate Y = -msign(A)
        self._gpu_run_ns_polar_on_buf(
            ops,
            in_buf=skew_a,
            out_buf=skew_q,
            rows=rows,
            cols=rows,
            coeffs=self.coeffs,
            safety_factor=self.safety_factor,
            g_buf=skew_g,
            b_buf=skew_b,
            tmp_buf=skew_a,
        )
        m2 = rows * rows
        ops.append(
            lambda _q=skew_q, _n=m2: launch_linear_combine3(
                _q, _q, _q, _q, numel=_n, c0=-1.0, c1=0.0, c2=0.0, target=tgt
            )
        )
        # 4. YW = Y @ W and Y2W = Y @ YW
        ops.append(
            lambda _y=skew_q, _w=param, _o=yw, _r=rows, _c=cols: launch_poly_apply_gemm(
                _y, _w, _w, _o, m=_r, n=_c, k=_r, a=0.0, beta=1.0, target=tgt
            )
        )
        ops.append(
            lambda _y=skew_q, _yw=yw, _o=y2w, _r=rows, _c=cols: launch_poly_apply_gemm(
                _y, _yw, _yw, _o, m=_r, n=_c, k=_r, a=0.0, beta=1.0, target=tgt
            )
        )
        # 5. Graph-safe closed-form Cayley retraction reading device lr
        ops.append(
            lambda _w=param, _yw=yw, _y2w=y2w, _o=x0, _lr=self._s_lr, _n=numel: launch_skewon_cayley_step(
                _w, _yw, _y2w, _o, _lr, numel=_n, target=tgt
            )
        )
        # 6. Optional Taylor quintic polish back onto St(rows, cols)
        if self.polish_steps > 0:
            self._gpu_run_taylor_retract(
                ops,
                w_cand=x0,
                w_dst=param,
                rows=rows,
                cols=cols,
                upper_bound=1.02,
                retract_steps=self.polish_steps,
            )
        else:
            ops.append(
                lambda _s=x0, _d=param, _n=numel: launch_linear_combine3(
                    _s, _s, _s, _d, numel=_n, c0=1.0, c1=0.0, c2=0.0, target=tgt
                )
            )
        return ops


# ---------------------------------------------------------------------------
# 6. Mano — Oblique Manifold Optimizer (Jan 2026, arXiv:2601.23000)
# ---------------------------------------------------------------------------


class Mano(_SpectralArenaOptimizerBase):
    """*Mano* (Gu & Xie, Jan 2026, ``arXiv:2601.23000``) Oblique-manifold optimizer.

    Projects momentum onto the Oblique-manifold tangent space ``T_W OB(m, n)`` column-by-column
    (``T_{:,j} = M_{:,j} - <W_{:,j}, M_{:,j}> W_{:,j}``), unit-normalizes each tangent column,
    and retracts back to unit-norm columns ``||W_{:,j}||_2 = 1`` in a **single fused pure-PTX
    8.8 kernel** with **zero GEMMs** and **zero matrix scratch workspace**.
    """

    optimizer_family = "riemannian_oblique_mano"
    needs_matrix_scratch = False

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 5e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
        max_grad_norm: float | None = None,
        emulate_bf16: bool = False,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        super().__init__(
            params,
            name="Mano",
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            eps=eps,
            max_grad_norm=max_grad_norm,
            nesterov=False,
            emulate_bf16=emulate_bf16,
            target=target,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )

    def _step_param_numpy(self, name: str, param: np.ndarray, grad: np.ndarray, clip_scale: float) -> None:
        w = _np_read_f64(param)
        g = _np_read_f64(grad) * float(clip_scale)
        m = self._np_m[name]
        w_new, m_new, _tangent = mano_oblique_step_f64(
            w,
            g,
            m,
            lr=self.lr,
            beta=self.momentum,
            weight_decay=self.weight_decay,
            eps=self.eps,
        )
        m[...] = bf16_round(m_new).astype(np.float64) if self.emulate_bf16 else m_new
        if self.emulate_bf16:
            w_new = bf16_round(w_new).astype(np.float64)
        _np_write_back(param, w_new)

    def _build_param_gpu_ops(self, name: str, param: Any, grad: Any) -> list[Callable[[], None]]:
        tgt = self.target
        assert self.m_arena is not None
        rows, cols = int(param.shape[0]), int(param.shape[1])
        m_view = self.m_arena.view("m", name)
        return [
            lambda _w=param, _g=grad, _m=m_view, _lr=self._s_lr, _cs=self._s_clip_scale, _r=rows, _c=cols: (
                launch_mano_oblique_step(
                    _w,
                    _g,
                    _m,
                    _lr,
                    _cs,
                    rows=_r,
                    cols=_c,
                    beta=self.momentum,
                    weight_decay=self.weight_decay,
                    eps=self.eps,
                    target=tgt,
                )
            )
        ]


ALL_OPTIMIZER_CLASSES: dict[str, type[_SpectralArenaOptimizerBase]] = {
    "muon_ns": MuonNS,
    "polar_express": PolarExpressMuon,
    "gram_ns": GramNSMuon,
    "imuon": IMuon,
    "skewon": Skewon,
    "mano": Mano,
}


def make_optimizer(name: str, params: dict[str, Any], **kwargs: Any) -> _SpectralArenaOptimizerBase:
    """Instantiate any of the 6 spectral/Riemannian optimizers by canonical name."""
    key = str(name).strip().lower()
    if key not in ALL_OPTIMIZER_CLASSES:
        raise ValueError(f"Unknown optimizer {name!r}; expected one of {tuple(ALL_OPTIMIZER_CLASSES)}")
    return ALL_OPTIMIZER_CLASSES[key](params, **kwargs)
