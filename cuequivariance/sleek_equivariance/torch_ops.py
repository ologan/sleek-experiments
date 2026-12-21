# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch ``torch.library.custom_op`` bindings for all 4 Sleek Blackwell equivariance ops.

All 4 ops (``spherical_harmonics``, ``segmented_tensor_product``, ``triangle_multiplicative_update``,
and ``attention_pair_bias``) are registered via ``@torch.library.custom_op`` + ``register_fake`` +
``register_autograd`` for 100% ``torch.compile(fullgraph=True)`` and ``loss.backward()`` support.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any

import torch

_assume_const = getattr(getattr(torch, "compiler", None), "assume_constant_result", lambda fn: fn)


class _BoundedRegistry:
    """Thread-safe bounded LRU cache preventing unbounded strong-reference growth in custom-op registries."""

    def __init__(self, *, maxsize: int = 256, lock: threading.Lock | None = None) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = lock if lock is not None else threading.Lock()
        self._data: OrderedDict[str, Any] = OrderedDict()

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            val = self._data[key]
            self._data.move_to_end(key)
            return val

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)


_EQ_OPS_READY = False
_EQ_OPS_LOCK = threading.Lock()
_STP_REGISTRY = _BoundedRegistry(maxsize=256, lock=_EQ_OPS_LOCK)


def _stp_content_key(stp: Any) -> str:
    """Content-based cache key for ``SegmentedTensorProduct`` (avoids strong-ref ``id()`` leaks)."""
    cached = getattr(stp, "_sleek_content_key", None)
    if cached is not None:
        return str(cached)
    h = hashlib.sha256()
    hdr = f"l1={stp.l1}|l2={stp.l2}|l3={stp.l3}|nw={stp.n_weights}|pew={int(stp.per_edge_weight)}|"
    h.update(hdr.encode("utf-8"))
    for i, j, k, w, cg in stp.instructions:
        h.update(f"{i},{j},{k},{w},{cg:.12g};".encode("utf-8"))
    key = f"stp:{h.hexdigest()[:24]}"
    try:
        object.__setattr__(stp, "_sleek_content_key", key)
    except Exception:
        pass
    return key


def _empty_sentinel(ref: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    return ref.new_empty((0,), dtype=(ref.dtype if dtype is None else dtype))


@_assume_const
def _ensure_eq_custom_ops() -> None:
    global _EQ_OPS_READY
    if _EQ_OPS_READY:
        return
    with _EQ_OPS_LOCK:
        if _EQ_OPS_READY:
            return

        # ------------------------------------------------------------------ 1. Spherical Harmonics
        @torch.library.custom_op("sleek_eq::spherical_harmonics_fwd", mutates_args=())
        def _sh_fwd(
            vecs: torch.Tensor, l_max: int, normalize: bool, normalization: str, target: str
        ) -> torch.Tensor:
            from . import spherical_harmonics as _eq_sh

            return _eq_sh(
                vecs.contiguous(),
                l_max=int(l_max),
                normalize=bool(normalize),
                normalization=str(normalization),
                target=target or None,
            )

        @_sh_fwd.register_fake
        def _sh_fwd_fake(
            vecs: torch.Tensor, l_max: int, normalize: bool, normalization: str, target: str
        ) -> torch.Tensor:
            return vecs.new_empty(tuple(vecs.shape[:-1]) + ((int(l_max) + 1) ** 2,))

        @torch.library.custom_op("sleek_eq::spherical_harmonics_bwd", mutates_args=())
        def _sh_bwd(
            vecs: torch.Tensor,
            grad_out: torch.Tensor,
            l_max: int,
            normalize: bool,
            normalization: str,
            target: str,
        ) -> torch.Tensor:
            from . import spherical_harmonics_backward as _eq_sh_bwd

            return _eq_sh_bwd(
                vecs.contiguous(),
                grad_out.contiguous(),
                l_max=int(l_max),
                normalize=bool(normalize),
                normalization=str(normalization),
                target=target or None,
            )

        @_sh_bwd.register_fake
        def _sh_bwd_fake(
            vecs: torch.Tensor,
            grad_out: torch.Tensor,
            l_max: int,
            normalize: bool,
            normalization: str,
            target: str,
        ) -> torch.Tensor:
            return torch.empty_like(vecs)

        def _sh_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            vecs, l_max, normalize, normalization, target = inputs
            ctx.save_for_backward(vecs)
            ctx.l_max = int(l_max)
            ctx.normalize = bool(normalize)
            ctx.normalization = str(normalization)
            ctx.target = str(target)

        def _sh_backward(ctx: Any, grad_out: torch.Tensor):
            (vecs,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            dv = torch.ops.sleek_eq.spherical_harmonics_bwd(
                vecs, grad_out.contiguous(), ctx.l_max, ctx.normalize, ctx.normalization, ctx.target
            )
            return dv, None, None, None, None

        _sh_fwd.register_autograd(_sh_backward, setup_context=_sh_setup)

        # ------------------------------------------------------------------ 2. Segmented Tensor Product
        @torch.library.custom_op("sleek_eq::stp_fwd", mutates_args=())
        def _stp_fwd(
            x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, stp_key: str, target: str
        ) -> torch.Tensor:
            stp = _STP_REGISTRY[stp_key]
            return stp.forward(x.contiguous(), y.contiguous(), weight.contiguous(), target=target or None)

        @_stp_fwd.register_fake
        def _stp_fwd_fake(
            x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, stp_key: str, target: str
        ) -> torch.Tensor:
            stp = _STP_REGISTRY[stp_key]
            return x.new_empty((x.shape[0], x.shape[1], stp.l3))

        @torch.library.custom_op("sleek_eq::stp_bwd", mutates_args=())
        def _stp_bwd(
            x: torch.Tensor,
            y: torch.Tensor,
            weight: torch.Tensor,
            grad_out: torch.Tensor,
            stp_key: str,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            stp = _STP_REGISTRY[stp_key]
            return stp.backward(
                x.contiguous(), y.contiguous(), weight.contiguous(), grad_out.contiguous(), target=target or None
            )

        @_stp_bwd.register_fake
        def _stp_bwd_fake(
            x: torch.Tensor,
            y: torch.Tensor,
            weight: torch.Tensor,
            grad_out: torch.Tensor,
            stp_key: str,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(y), torch.empty_like(weight)

        def _stp_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            x, y, weight, stp_key, target = inputs
            ctx.save_for_backward(x, y, weight)
            ctx.stp_key = str(stp_key)
            ctx.target = str(target)

        def _stp_backward(ctx: Any, grad_out: torch.Tensor):
            x, y, weight = ctx.saved_tensors
            dx, dy, dw = torch.ops.sleek_eq.stp_bwd(x, y, weight, grad_out.contiguous(), ctx.stp_key, ctx.target)
            return (
                dx if ctx.needs_input_grad[0] else None,
                dy if ctx.needs_input_grad[1] else None,
                dw if ctx.needs_input_grad[2] else None,
                None,
                None,
            )

        _stp_fwd.register_autograd(_stp_backward, setup_context=_stp_setup)

        # ------------------------------------------------------------------ 3. Triangle Multiplicative Update
        @torch.library.custom_op("sleek_eq::trimul_fwd", mutates_args=())
        def _trimul_fwd(
            x: torch.Tensor,
            mask: torch.Tensor | None,
            norm_in_w: torch.Tensor,
            norm_in_b: torch.Tensor,
            p_in_w: torch.Tensor,
            g_in_w: torch.Tensor,
            norm_out_w: torch.Tensor,
            norm_out_b: torch.Tensor,
            p_out_w: torch.Tensor,
            g_out_w: torch.Tensor,
            direction: str,
            eps: float,
            target: str,
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            from . import triangle_multiplicative_update as _eq_trimul

            y, saved = _eq_trimul(
                x.contiguous(),
                direction=direction,
                mask=mask.contiguous() if mask is not None else None,
                norm_in_weight=norm_in_w.contiguous(),
                norm_in_bias=norm_in_b.contiguous(),
                p_in_weight=p_in_w.contiguous(),
                g_in_weight=g_in_w.contiguous(),
                norm_out_weight=norm_out_w.contiguous(),
                norm_out_bias=norm_out_b.contiguous(),
                p_out_weight=p_out_w.contiguous(),
                g_out_weight=g_out_w.contiguous(),
                eps=float(eps),
                return_saved=True,
                target=target or None,
            )
            return (
                y,
                saved["x_norm"],
                saved["mu_in"],
                saved["rstd_in"],
                saved["p_in"],
                saved["g_in"],
                saved["a_bc"],
                saved["b_bc"],
                saved["z_bnnc"],
                saved["z_norm"],
                saved["mu_out"],
                saved["rstd_out"],
                saved["y_lin"],
                saved["g_out"],
            )

        @_trimul_fwd.register_fake
        def _trimul_fwd_fake(
            x: torch.Tensor,
            mask: torch.Tensor | None,
            norm_in_w: torch.Tensor,
            norm_in_b: torch.Tensor,
            p_in_w: torch.Tensor,
            g_in_w: torch.Tensor,
            norm_out_w: torch.Tensor,
            norm_out_b: torch.Tensor,
            p_out_w: torch.Tensor,
            g_out_w: torch.Tensor,
            direction: str,
            eps: float,
            target: str,
        ):
            b_dim, n, _, c_in = x.shape
            c_hid = p_in_w.shape[0] // 2
            c_out = p_out_w.shape[0]
            bnn = b_dim * n * n
            bf16 = torch.bfloat16
            f32 = torch.float32
            return (
                x.new_empty((b_dim, n, n, c_out), dtype=bf16),
                x.new_empty((bnn, c_in), dtype=bf16),
                x.new_empty((bnn,), dtype=f32),
                x.new_empty((bnn,), dtype=f32),
                x.new_empty((bnn, 2 * c_hid), dtype=bf16),
                x.new_empty((bnn, 2 * c_hid), dtype=bf16),
                x.new_empty((b_dim, c_hid, n, n), dtype=bf16),
                x.new_empty((b_dim, c_hid, n, n), dtype=bf16),
                x.new_empty((b_dim, n, n, c_hid), dtype=bf16),
                x.new_empty((bnn, c_hid), dtype=bf16),
                x.new_empty((bnn,), dtype=f32),
                x.new_empty((bnn,), dtype=f32),
                x.new_empty((bnn, c_out), dtype=bf16),
                x.new_empty((bnn, c_out), dtype=bf16),
            )

        @torch.library.custom_op("sleek_eq::trimul_bwd", mutates_args=())
        def _trimul_bwd(
            grad_y: torch.Tensor,
            x: torch.Tensor,
            mask: torch.Tensor | None,
            norm_in_w: torch.Tensor,
            p_in_w: torch.Tensor,
            g_in_w: torch.Tensor,
            norm_out_w: torch.Tensor,
            p_out_w: torch.Tensor,
            g_out_w: torch.Tensor,
            x_norm: torch.Tensor,
            mu_in: torch.Tensor,
            rstd_in: torch.Tensor,
            p_in: torch.Tensor,
            g_in: torch.Tensor,
            a_bc: torch.Tensor,
            b_bc: torch.Tensor,
            z_bnnc: torch.Tensor,
            z_norm: torch.Tensor,
            mu_out: torch.Tensor,
            rstd_out: torch.Tensor,
            y_lin: torch.Tensor,
            g_out: torch.Tensor,
            direction: str,
            target: str,
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            from . import triangle_multiplicative_update_backward as _eq_trimul_bwd

            saved = {
                "x_norm": x_norm,
                "mu_in": mu_in,
                "rstd_in": rstd_in,
                "p_in": p_in,
                "g_in": g_in,
                "a_bc": a_bc,
                "b_bc": b_bc,
                "z_bnnc": z_bnnc,
                "z_norm": z_norm,
                "mu_out": mu_out,
                "rstd_out": rstd_out,
                "y_lin": y_lin,
                "g_out": g_out,
            }
            g = _eq_trimul_bwd(
                grad_y.contiguous(),
                x.contiguous(),
                saved,
                direction=direction,
                mask=mask.contiguous() if mask is not None else None,
                norm_in_weight=norm_in_w.contiguous(),
                p_in_weight=p_in_w.contiguous(),
                g_in_weight=g_in_w.contiguous(),
                norm_out_weight=norm_out_w.contiguous(),
                p_out_weight=p_out_w.contiguous(),
                g_out_weight=g_out_w.contiguous(),
                target=target or None,
            )
            return (
                g["dx"],
                g["d_norm_in_weight"],
                g["d_norm_in_bias"],
                g["d_p_in_weight"],
                g["d_g_in_weight"],
                g["d_norm_out_weight"],
                g["d_norm_out_bias"],
                g["d_p_out_weight"],
                g["d_g_out_weight"],
            )

        @_trimul_bwd.register_fake
        def _trimul_bwd_fake(
            grad_y: torch.Tensor,
            x: torch.Tensor,
            mask: torch.Tensor | None,
            norm_in_w: torch.Tensor,
            p_in_w: torch.Tensor,
            g_in_w: torch.Tensor,
            norm_out_w: torch.Tensor,
            p_out_w: torch.Tensor,
            g_out_w: torch.Tensor,
            x_norm: torch.Tensor,
            mu_in: torch.Tensor,
            rstd_in: torch.Tensor,
            p_in: torch.Tensor,
            g_in: torch.Tensor,
            a_bc: torch.Tensor,
            b_bc: torch.Tensor,
            z_bnnc: torch.Tensor,
            z_norm: torch.Tensor,
            mu_out: torch.Tensor,
            rstd_out: torch.Tensor,
            y_lin: torch.Tensor,
            g_out: torch.Tensor,
            direction: str,
            target: str,
        ):
            return (
                torch.empty_like(x),
                torch.empty_like(norm_in_w),
                torch.empty_like(norm_in_w),
                torch.empty_like(p_in_w),
                torch.empty_like(g_in_w),
                torch.empty_like(norm_out_w),
                torch.empty_like(norm_out_w),
                torch.empty_like(p_out_w),
                torch.empty_like(g_out_w),
            )

        def _trimul_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
            (
                x,
                mask,
                norm_in_w,
                _norm_in_b,
                p_in_w,
                g_in_w,
                norm_out_w,
                _norm_out_b,
                p_out_w,
                g_out_w,
                direction,
                _eps,
                target,
            ) = inputs
            saved_13 = output[1:]
            ctx.save_for_backward(x, mask, norm_in_w, p_in_w, g_in_w, norm_out_w, p_out_w, g_out_w, *saved_13)
            ctx.direction = str(direction)
            ctx.target = str(target)

        def _trimul_backward(ctx: Any, grad_y: torch.Tensor, *_unused: torch.Tensor | None):
            (
                x,
                mask,
                norm_in_w,
                p_in_w,
                g_in_w,
                norm_out_w,
                p_out_w,
                g_out_w,
                x_norm,
                mu_in,
                rstd_in,
                p_in,
                g_in,
                a_bc,
                b_bc,
                z_bnnc,
                z_norm,
                mu_out,
                rstd_out,
                y_lin,
                g_out,
            ) = ctx.saved_tensors
            (
                dx,
                d_niw,
                d_nib,
                d_piw,
                d_giw,
                d_now,
                d_nob,
                d_pow,
                d_gow,
            ) = torch.ops.sleek_eq.trimul_bwd(
                grad_y.contiguous(),
                x,
                mask,
                norm_in_w,
                p_in_w,
                g_in_w,
                norm_out_w,
                p_out_w,
                g_out_w,
                x_norm,
                mu_in,
                rstd_in,
                p_in,
                g_in,
                a_bc,
                b_bc,
                z_bnnc,
                z_norm,
                mu_out,
                rstd_out,
                y_lin,
                g_out,
                ctx.direction,
                ctx.target,
            )
            needs = ctx.needs_input_grad
            return (
                dx if needs[0] else None,
                None,
                d_niw if needs[2] else None,
                d_nib if needs[3] else None,
                d_piw if needs[4] else None,
                d_giw if needs[5] else None,
                d_now if needs[6] else None,
                d_nob if needs[7] else None,
                d_pow if needs[8] else None,
                d_gow if needs[9] else None,
                None,
                None,
                None,
            )

        _trimul_fwd.register_autograd(_trimul_backward, setup_context=_trimul_setup)

        # ------------------------------------------------------------------ 4. Attention with Pair Bias
        @torch.library.custom_op("sleek_eq::apb_fwd", mutates_args=())
        def _apb_fwd(
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None,
            w_q: torch.Tensor,
            w_k: torch.Tensor,
            w_v: torch.Tensor,
            w_z: torch.Tensor | None,
            w_g: torch.Tensor,
            w_o: torch.Tensor,
            b_q: torch.Tensor | None,
            b_k: torch.Tensor | None,
            b_v: torch.Tensor | None,
            b_z: torch.Tensor | None,
            b_g: torch.Tensor | None,
            b_o: torch.Tensor | None,
            norm_s_w: torch.Tensor | None,
            norm_s_b: torch.Tensor | None,
            norm_z_w: torch.Tensor | None,
            norm_z_b: torch.Tensor | None,
            num_heads: int,
            norm_kind: str,
            eps: float,
            is_cached_z_proj: bool,
            target: str,
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            from . import attention_pair_bias as _eq_apb

            out, saved = _eq_apb(
                s.contiguous(),
                z.contiguous(),
                num_heads=int(num_heads),
                w_q=w_q.contiguous(),
                w_k=w_k.contiguous(),
                w_v=w_v.contiguous(),
                w_z=w_z.contiguous() if w_z is not None else None,
                w_g=w_g.contiguous(),
                w_o=w_o.contiguous(),
                b_q=b_q.contiguous() if b_q is not None else None,
                b_k=b_k.contiguous() if b_k is not None else None,
                b_v=b_v.contiguous() if b_v is not None else None,
                b_z=b_z.contiguous() if b_z is not None else None,
                b_g=b_g.contiguous() if b_g is not None else None,
                b_o=b_o.contiguous() if b_o is not None else None,
                mask=mask.contiguous() if mask is not None else None,
                norm_s_weight=norm_s_w.contiguous() if norm_s_w is not None else None,
                norm_s_bias=norm_s_b.contiguous() if norm_s_b is not None else None,
                norm_z_weight=norm_z_w.contiguous() if norm_z_w is not None else None,
                norm_z_bias=norm_z_b.contiguous() if norm_z_b is not None else None,
                norm_kind=str(norm_kind),
                eps=float(eps),
                is_cached_z_proj=bool(is_cached_z_proj),
                need_z_grad=True,
                return_saved=True,
                target=target or None,
            )
            # Avoid aliasing inputs s / z in custom_op outputs: use (0,) sentinels when un-normed/cached.
            s_in_out = saved["s_in"] if norm_s_w is not None else _empty_sentinel(s, torch.bfloat16)
            mu_s_out = saved["mu_s"] if saved["mu_s"] is not None else _empty_sentinel(s, torch.float32)
            rs_s_out = saved["rs_s"] if saved["rs_s"] is not None else _empty_sentinel(s, torch.float32)
            z_norm_out = (
                saved["z_norm"]
                if ((not is_cached_z_proj) and norm_z_w is not None and saved["z_norm"] is not None)
                else _empty_sentinel(s, torch.bfloat16)
            )
            mu_z_out = saved["mu_z"] if saved["mu_z"] is not None else _empty_sentinel(s, torch.float32)
            rs_z_out = saved["rs_z"] if saved["rs_z"] is not None else _empty_sentinel(s, torch.float32)
            z_bias_out = saved["z_bias_5d"] if (not is_cached_z_proj) else _empty_sentinel(s, torch.float32)
            return (
                out,
                s_in_out,
                mu_s_out,
                rs_s_out,
                saved["q_4d"],
                saved["k_4d"],
                saved["v_4d"],
                saved["o_4d"],
                saved["lse"],
                saved["o_bthd"],
                saved["g_lin"],
                saved["gated"],
                z_norm_out,
                mu_z_out,
                rs_z_out,
                z_bias_out,
            )

        @_apb_fwd.register_fake
        def _apb_fwd_fake(
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None,
            w_q: torch.Tensor,
            w_k: torch.Tensor,
            w_v: torch.Tensor,
            w_z: torch.Tensor | None,
            w_g: torch.Tensor,
            w_o: torch.Tensor,
            b_q: torch.Tensor | None,
            b_k: torch.Tensor | None,
            b_v: torch.Tensor | None,
            b_z: torch.Tensor | None,
            b_g: torch.Tensor | None,
            b_o: torch.Tensor | None,
            norm_s_w: torch.Tensor | None,
            norm_s_b: torch.Tensor | None,
            norm_z_w: torch.Tensor | None,
            norm_z_b: torch.Tensor | None,
            num_heads: int,
            norm_kind: str,
            eps: float,
            is_cached_z_proj: bool,
            target: str,
        ):
            if s.dim() == 3:
                b_dim, n, d_s = s.shape
                m_rep = 1
            else:
                b_dim, m_rep, n, d_s = s.shape
            h = int(num_heads)
            hd = w_q.shape[0]
            d_head = hd // h
            bm = b_dim * m_rep
            bmn = bm * n
            bf16 = torch.bfloat16
            f32 = torch.float32
            has_ns = norm_s_w is not None
            has_nz = (not is_cached_z_proj) and (norm_z_w is not None)
            is_ln = norm_kind == "layer_norm"
            bnn = b_dim * n * n
            return (
                s.new_empty(s.shape, dtype=bf16),
                s.new_empty((bmn, d_s), dtype=bf16) if has_ns else _empty_sentinel(s, bf16),
                s.new_empty((bmn,), dtype=f32) if (has_ns and is_ln) else _empty_sentinel(s, f32),
                s.new_empty((bmn,), dtype=f32) if has_ns else _empty_sentinel(s, f32),
                s.new_empty((bm, h, n, d_head), dtype=bf16),
                s.new_empty((bm, h, n, d_head), dtype=bf16),
                s.new_empty((bm, h, n, d_head), dtype=bf16),
                s.new_empty((bm, h, n, d_head), dtype=bf16),
                s.new_empty((bm, h, n), dtype=f32),
                s.new_empty((bmn, hd), dtype=bf16),
                s.new_empty((bmn, hd), dtype=bf16),
                s.new_empty((bmn, hd), dtype=bf16),
                s.new_empty((bnn, z.shape[-1]), dtype=bf16) if has_nz else _empty_sentinel(s, bf16),
                s.new_empty((bnn,), dtype=f32) if (has_nz and is_ln) else _empty_sentinel(s, f32),
                s.new_empty((bnn,), dtype=f32) if has_nz else _empty_sentinel(s, f32),
                s.new_empty((b_dim, 1, h, n, n), dtype=f32) if (not is_cached_z_proj) else _empty_sentinel(s, f32),
            )

        @torch.library.custom_op("sleek_eq::apb_bwd", mutates_args=())
        def _apb_bwd(
            grad_out: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None,
            w_q: torch.Tensor,
            w_k: torch.Tensor,
            w_v: torch.Tensor,
            w_z: torch.Tensor | None,
            w_g: torch.Tensor,
            w_o: torch.Tensor,
            norm_s_w: torch.Tensor | None,
            norm_z_w: torch.Tensor | None,
            s_in_t: torch.Tensor,
            mu_s_t: torch.Tensor,
            rs_s_t: torch.Tensor,
            q_4d: torch.Tensor,
            k_4d: torch.Tensor,
            v_4d: torch.Tensor,
            o_4d: torch.Tensor,
            lse: torch.Tensor,
            o_bthd: torch.Tensor,
            g_lin: torch.Tensor,
            gated: torch.Tensor,
            z_norm_t: torch.Tensor,
            mu_z_t: torch.Tensor,
            rs_z_t: torch.Tensor,
            z_bias_5d_t: torch.Tensor,
            num_heads: int,
            has_b_q: bool,
            has_b_k: bool,
            has_b_v: bool,
            has_b_z: bool,
            has_b_g: bool,
            has_b_o: bool,
            norm_kind: str,
            is_cached_z_proj: bool,
            target: str,
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            from . import attention_pair_bias_backward as _eq_apb_bwd
            from ._common import _get_compiled_apb_attention

            s_c = s.contiguous()
            z_c = z.contiguous()
            is_3d = s_c.dim() == 3
            if is_3d:
                b_dim, n, d_s = (int(v) for v in s_c.shape)
                m_rep = 1
            else:
                b_dim, m_rep, n, d_s = (int(v) for v in s_c.shape)
            h = int(num_heads)
            hd = int(w_q.shape[0])
            d_head = hd // h
            bm = b_dim * m_rep
            bmn = bm * n
            km_2d = mask.contiguous().reshape((bm, n)) if mask is not None else None

            ca = _get_compiled_apb_attention(
                head_dim=d_head,
                key_mask=(km_2d is not None),
                score_bias_grad=True,
                target=target or None,
            )

            s_in = s_in_t if norm_s_w is not None else s_c.reshape((bmn, d_s))
            mu_s = mu_s_t if (norm_s_w is not None and norm_kind == "layer_norm") else None
            rs_s = rs_s_t if norm_s_w is not None else None
            if is_cached_z_proj:
                z_norm = None
                mu_z = None
                rs_z = None
                z_proj_4d = z_c if z_c.dtype == torch.float32 else z_c.to(torch.float32)
                z_bias_5d = z_proj_4d.reshape((b_dim, 1, h, n, n))
            else:
                z_norm = z_norm_t if norm_z_w is not None else z_c.reshape((b_dim * n * n, int(z_c.shape[-1])))
                mu_z = mu_z_t if (norm_z_w is not None and norm_kind == "layer_norm") else None
                rs_z = rs_z_t if norm_z_w is not None else None
                z_bias_5d = z_bias_5d_t
                z_proj_4d = z_bias_5d.reshape((b_dim, h, n, n))

            saved = {
                "ca": ca,
                "s_in": s_in,
                "mu_s": mu_s,
                "rs_s": rs_s,
                "q_4d": q_4d,
                "k_4d": k_4d,
                "v_4d": v_4d,
                "o_4d": o_4d,
                "lse": lse,
                "o_bthd": o_bthd,
                "g_lin": g_lin,
                "gated": gated,
                "z_norm": z_norm,
                "mu_z": mu_z,
                "rs_z": rs_z,
                "z_bias_5d": z_bias_5d,
                "z_proj_4d": z_proj_4d,
                "km_2d": km_2d,
                "is_3d": is_3d,
                "dims": (b_dim, m_rep, n, d_s, h, d_head),
            }
            g = _eq_apb_bwd(
                grad_out.contiguous(),
                s_c,
                z_c,
                saved,
                w_q=w_q.contiguous(),
                w_k=w_k.contiguous(),
                w_v=w_v.contiguous(),
                w_z=w_z.contiguous() if w_z is not None else None,
                w_g=w_g.contiguous(),
                w_o=w_o.contiguous(),
                has_b_q=bool(has_b_q),
                has_b_k=bool(has_b_k),
                has_b_v=bool(has_b_v),
                has_b_z=bool(has_b_z),
                has_b_g=bool(has_b_g),
                has_b_o=bool(has_b_o),
                norm_s_weight=norm_s_w.contiguous() if norm_s_w is not None else None,
                norm_z_weight=norm_z_w.contiguous() if norm_z_w is not None else None,
                norm_kind=str(norm_kind),
                is_cached_z_proj=bool(is_cached_z_proj),
                target=target or None,
            )

            def _opt(val: torch.Tensor | None, ref: torch.Tensor = s) -> torch.Tensor:
                return val if val is not None else _empty_sentinel(ref)

            return (
                g["ds"],
                g["dz"],
                g["d_w_q"],
                g["d_w_k"],
                g["d_w_v"],
                _opt(g["d_w_z"]),
                g["d_w_g"],
                g["d_w_o"],
                _opt(g["d_b_q"]),
                _opt(g["d_b_k"]),
                _opt(g["d_b_v"]),
                _opt(g["d_b_z"]),
                _opt(g["d_b_g"]),
                _opt(g["d_b_o"]),
                _opt(g["d_norm_s_weight"], norm_s_w if norm_s_w is not None else s),
                _opt(g["d_norm_s_bias"], norm_s_w if norm_s_w is not None else s),
                _opt(g["d_norm_z_weight"], norm_z_w if norm_z_w is not None else s),
                _opt(g["d_norm_z_bias"], norm_z_w if norm_z_w is not None else s),
            )

        @_apb_bwd.register_fake
        def _apb_bwd_fake(
            grad_out: torch.Tensor,
            s: torch.Tensor,
            z: torch.Tensor,
            mask: torch.Tensor | None,
            w_q: torch.Tensor,
            w_k: torch.Tensor,
            w_v: torch.Tensor,
            w_z: torch.Tensor | None,
            w_g: torch.Tensor,
            w_o: torch.Tensor,
            norm_s_w: torch.Tensor | None,
            norm_z_w: torch.Tensor | None,
            s_in_t: torch.Tensor,
            mu_s_t: torch.Tensor,
            rs_s_t: torch.Tensor,
            q_4d: torch.Tensor,
            k_4d: torch.Tensor,
            v_4d: torch.Tensor,
            o_4d: torch.Tensor,
            lse: torch.Tensor,
            o_bthd: torch.Tensor,
            g_lin: torch.Tensor,
            gated: torch.Tensor,
            z_norm_t: torch.Tensor,
            mu_z_t: torch.Tensor,
            rs_z_t: torch.Tensor,
            z_bias_5d_t: torch.Tensor,
            num_heads: int,
            has_b_q: bool,
            has_b_k: bool,
            has_b_v: bool,
            has_b_z: bool,
            has_b_g: bool,
            has_b_o: bool,
            norm_kind: str,
            is_cached_z_proj: bool,
            target: str,
        ):
            hd = w_q.shape[0]
            d_s = s.shape[-1]
            h = int(num_heads)
            bf16 = torch.bfloat16
            is_ln = norm_kind == "layer_norm"
            dz_fake = z.new_empty(z.shape, dtype=torch.float32) if is_cached_z_proj else torch.empty_like(z)
            return (
                torch.empty_like(s),
                dz_fake,
                torch.empty_like(w_q),
                torch.empty_like(w_k),
                torch.empty_like(w_v),
                torch.empty_like(w_z) if (w_z is not None and not is_cached_z_proj) else _empty_sentinel(s),
                torch.empty_like(w_g),
                torch.empty_like(w_o),
                s.new_empty((hd,), dtype=bf16) if has_b_q else _empty_sentinel(s),
                s.new_empty((hd,), dtype=bf16) if has_b_k else _empty_sentinel(s),
                s.new_empty((hd,), dtype=bf16) if has_b_v else _empty_sentinel(s),
                s.new_empty((h,), dtype=bf16) if (has_b_z and not is_cached_z_proj) else _empty_sentinel(s),
                s.new_empty((hd,), dtype=bf16) if has_b_g else _empty_sentinel(s),
                s.new_empty((d_s,), dtype=bf16) if has_b_o else _empty_sentinel(s),
                torch.empty_like(norm_s_w) if norm_s_w is not None else _empty_sentinel(s),
                torch.empty_like(norm_s_w) if (norm_s_w is not None and is_ln) else _empty_sentinel(s),
                torch.empty_like(norm_z_w) if (norm_z_w is not None and not is_cached_z_proj) else _empty_sentinel(s),
                torch.empty_like(norm_z_w) if (norm_z_w is not None and not is_cached_z_proj and is_ln) else _empty_sentinel(s),
            )

        def _apb_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
            (
                s,
                z,
                mask,
                w_q,
                w_k,
                w_v,
                w_z,
                w_g,
                w_o,
                b_q,
                b_k,
                b_v,
                b_z,
                b_g,
                b_o,
                norm_s_w,
                _norm_s_b,
                norm_z_w,
                _norm_z_b,
                num_heads,
                norm_kind,
                _eps,
                is_cached_z_proj,
                target,
            ) = inputs
            saved_15 = output[1:]
            ctx.save_for_backward(s, z, mask, w_q, w_k, w_v, w_z, w_g, w_o, norm_s_w, norm_z_w, *saved_15)
            ctx.has_b = (
                b_q is not None,
                b_k is not None,
                b_v is not None,
                b_z is not None,
                b_g is not None,
                b_o is not None,
            )
            ctx.num_heads = int(num_heads)
            ctx.norm_kind = str(norm_kind)
            ctx.is_cached_z_proj = bool(is_cached_z_proj)
            ctx.target = str(target)

        def _apb_backward(ctx: Any, grad_out: torch.Tensor, *_unused: torch.Tensor | None):
            (
                s,
                z,
                mask,
                w_q,
                w_k,
                w_v,
                w_z,
                w_g,
                w_o,
                norm_s_w,
                norm_z_w,
                s_in_t,
                mu_s_t,
                rs_s_t,
                q_4d,
                k_4d,
                v_4d,
                o_4d,
                lse,
                o_bthd,
                g_lin,
                gated,
                z_norm_t,
                mu_z_t,
                rs_z_t,
                z_bias_5d_t,
            ) = ctx.saved_tensors
            hbq, hbk, hbv, hbz, hbg, hbo = ctx.has_b
            (
                ds,
                dz,
                dw_q,
                dw_k,
                dw_v,
                dw_z,
                dw_g,
                dw_o,
                db_q,
                db_k,
                db_v,
                db_z,
                db_g,
                db_o,
                dns_w,
                dns_b,
                dnz_w,
                dnz_b,
            ) = torch.ops.sleek_eq.apb_bwd(
                grad_out.contiguous(),
                s,
                z,
                mask,
                w_q,
                w_k,
                w_v,
                w_z,
                w_g,
                w_o,
                norm_s_w,
                norm_z_w,
                s_in_t,
                mu_s_t,
                rs_s_t,
                q_4d,
                k_4d,
                v_4d,
                o_4d,
                lse,
                o_bthd,
                g_lin,
                gated,
                z_norm_t,
                mu_z_t,
                rs_z_t,
                z_bias_5d_t,
                ctx.num_heads,
                hbq,
                hbk,
                hbv,
                hbz,
                hbg,
                hbo,
                ctx.norm_kind,
                ctx.is_cached_z_proj,
                ctx.target,
            )
            needs = ctx.needs_input_grad

            def _pick(idx: int, t: torch.Tensor) -> torch.Tensor | None:
                return t if (needs[idx] and t.numel() > 0) else None

            return (
                ds if needs[0] else None,
                dz if needs[1] else None,
                None,
                dw_q if needs[3] else None,
                dw_k if needs[4] else None,
                dw_v if needs[5] else None,
                _pick(6, dw_z),
                dw_g if needs[7] else None,
                dw_o if needs[8] else None,
                _pick(9, db_q),
                _pick(10, db_k),
                _pick(11, db_v),
                _pick(12, db_z),
                _pick(13, db_g),
                _pick(14, db_o),
                _pick(15, dns_w),
                _pick(16, dns_b),
                _pick(17, dnz_w),
                _pick(18, dnz_b),
                None,
                None,
                None,
                None,
                None,
            )

        _apb_fwd.register_autograd(_apb_backward, setup_context=_apb_setup)
        _EQ_OPS_READY = True


def spherical_harmonics(
    vecs: torch.Tensor,
    *,
    l_max: int = 3,
    normalize: bool = True,
    normalization: str = "component",
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable zero-copy Blackwell spherical harmonics (``l_max in 0..4``, ``torch.compile(fullgraph=True)``)."""
    _ensure_eq_custom_ops()
    return torch.ops.sleek_eq.spherical_harmonics_fwd(vecs, int(l_max), bool(normalize), str(normalization), target or "")


@_assume_const
def _register_stp(stp: Any) -> str:
    _ensure_eq_custom_ops()
    key = _stp_content_key(stp)
    _STP_REGISTRY.set(key, stp)
    return key


def segmented_tensor_product(
    stp: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    *,
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable zero-copy Blackwell ``SegmentedTensorProduct`` (``torch.compile(fullgraph=True)``)."""
    key = _register_stp(stp)
    return torch.ops.sleek_eq.stp_fwd(x, y, weight, key, target or "")


def triangle_multiplicative_update(
    x: torch.Tensor,
    *,
    direction: str = "outgoing",
    mask: torch.Tensor | None = None,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    eps: float = 1e-5,
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable zero-copy Blackwell Triangle Multiplicative Update (``torch.compile(fullgraph=True)``)."""
    _ensure_eq_custom_ops()
    return torch.ops.sleek_eq.trimul_fwd(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
        str(direction),
        float(eps),
        target or "",
    )[0]


def attention_pair_bias(
    s: torch.Tensor,
    z: torch.Tensor,
    *,
    num_heads: int,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_g: torch.Tensor,
    w_o: torch.Tensor,
    w_z: torch.Tensor | None = None,
    b_q: torch.Tensor | None = None,
    b_k: torch.Tensor | None = None,
    b_v: torch.Tensor | None = None,
    b_z: torch.Tensor | None = None,
    b_g: torch.Tensor | None = None,
    b_o: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    norm_s_weight: torch.Tensor | None = None,
    norm_s_bias: torch.Tensor | None = None,
    norm_z_weight: torch.Tensor | None = None,
    norm_z_bias: torch.Tensor | None = None,
    norm_kind: str = "layer_norm",
    eps: float = 1e-5,
    is_cached_z_proj: bool = False,
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable zero-copy Blackwell Attention with Pair Bias (``torch.compile(fullgraph=True)``)."""
    _ensure_eq_custom_ops()
    return torch.ops.sleek_eq.apb_fwd(
        s,
        z,
        mask,
        w_q,
        w_k,
        w_v,
        w_z,
        w_g,
        w_o,
        b_q,
        b_k,
        b_v,
        b_z,
        b_g,
        b_o,
        norm_s_weight,
        norm_s_bias,
        norm_z_weight,
        norm_z_bias,
        int(num_heads),
        str(norm_kind),
        float(eps),
        bool(is_cached_z_proj),
        target or "",
    )[0]


__all__ = [
    "spherical_harmonics",
    "segmented_tensor_product",
    "triangle_multiplicative_update",
    "attention_pair_bias",
]
