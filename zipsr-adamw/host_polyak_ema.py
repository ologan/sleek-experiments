# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""0-GPU-Byte asynchronous host Polyak / EMA weight averager built on public Sleek APIs.

Maintains FP32 EMA / Polyak shadow weights strictly in host RAM (``0 B`` GPU VRAM!) using:
  - Double-buffered pinned host staging buffers (``sleek.empty(..., device="cpu", pin_memory=True)``),
  - A dedicated non-blocking ``sleek.cuda.Stream()`` + two CUDA events (``ev_opt_done``,
    ``ev_dtoh_done``) + ``sleek.cuda.memcpy_batch`` to transfer all GPU parameters DtoH in ONE
    batched Copy Engine transaction (0 SMs) overlapped with the next training step,
  - A background CPU worker thread applying vectorized in-place
    ``ema += decay_step * (bf16_to_f32(staged) - ema)`` (supporting both constant exponential
    decay ``beta`` and exact arithmetic Polyak tail averaging ``1/k`` over decay steps),
  - A clean zero-CUDA CPU reference mode (for NumPy / CPU Sleek tensors and unit tests).

100% PyTorch-free and uses public Sleek APIs only.
"""
from __future__ import annotations

import collections
import contextlib
import math
import queue
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import sleek
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

_STAGING_ALIGN_BYTES = 64
_EDM2_MAX_SIGMA_REL = 1.0 / math.sqrt(12.0)
_DEFAULT_EDM2_SIGMA_REL = 0.10
_EMBED_NAME_TOKENS: tuple[str, ...] = (
    "wte",
    "wpe",
    "embed",
    "lm_head",
    "tok_emb",
    "pos_emb",
)


def edm2_exp_to_std(gamma: float) -> float:
    """Map EDM2 power-function EMA exponent ``gamma >= 0`` to relative std ``sigma_rel``."""
    g = float(gamma)
    if not math.isfinite(g) or g < 0.0:
        raise ValueError(f"EDM2 gamma must be finite and >= 0.0, got {gamma!r}")
    return math.sqrt((g + 1.0) / (((g + 2.0) ** 2) * (g + 3.0)))


def edm2_std_to_exp(sigma_rel: float) -> float:
    """Solve the EDM2 cubic for exponent ``gamma >= 0`` given ``sigma_rel in (0, 1/sqrt(12)]``."""
    s = float(sigma_rel)
    if not math.isfinite(s) or s <= 0.0 or s > _EDM2_MAX_SIGMA_REL * (1.0 + 1e-12):
        raise ValueError(
            f"EDM2 sigma_rel must be in (0.0, {_EDM2_MAX_SIGMA_REL:.12f}], got {sigma_rel!r}"
        )
    c = 1.0 / (s * s)
    if c <= 12.0:
        return 0.0

    def _f(x: float) -> float:
        return ((x + 7.0) * x + (16.0 - c)) * x + (12.0 - c)

    def _df(x: float) -> float:
        return (3.0 * x + 14.0) * x + (16.0 - c)

    lo = 0.0
    hi = max(1.0, math.sqrt(c))
    while _f(hi) < 0.0:
        hi *= 2.0
    x = 0.5 * (lo + hi)
    for _ in range(80):
        fx = _f(x)
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if abs(fx) <= 1e-15 * max(1.0, c) and (hi - lo) <= 1e-15 * max(1.0, x):
            break
        dfx = _df(x)
        cand = x - fx / dfx if dfx > 0.0 else 0.5 * (lo + hi)
        x = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    return x


def _is_embed_param_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _EMBED_NAME_TOKENS)


def _staged_to_f32(arr: np.ndarray, dtype_tag: str) -> np.ndarray:
    if dtype_tag == "bfloat16":
        return bf16_u16_to_f32(arr)
    if dtype_tag == "float16":
        return arr.astype(np.float32)
    return arr.astype(np.float32, copy=False)


def _align_up(n: int, align: int = _STAGING_ALIGN_BYTES) -> int:
    return ((int(n) + align - 1) // align) * align


@dataclass(frozen=True)
class _ParamMeta:
    name: str
    shape: tuple[int, ...]
    numel: int
    dtype_tag: str  # "bfloat16", "float32", "float16"
    itemsize: int
    nbytes: int
    offset: int


def _inspect_param(name: str, p: Any) -> tuple[bool, tuple[int, ...], int, str, int]:
    """Return ``(is_cuda, shape, numel, dtype_tag, itemsize)`` for a NumPy array or Sleek Tensor."""
    if isinstance(p, np.ndarray):
        shape = tuple(int(d) for d in p.shape)
        numel = int(p.size)
        if p.dtype == np.uint16:
            return False, shape, numel, "bfloat16", 2
        if p.dtype == np.float32:
            return False, shape, numel, "float32", 4
        if p.dtype == np.float16:
            return False, shape, numel, "float16", 2
        raise TypeError(
            f"HostPolyakEMA: unsupported NumPy dtype {p.dtype} for {name!r}; "
            "expected uint16 (BF16), float32, or float16"
        )

    is_cuda = bool(getattr(p, "is_cuda", False))
    if hasattr(p, "is_contiguous") and not p.is_contiguous():
        raise ValueError(f"HostPolyakEMA: parameter {name!r} must be contiguous")
    shape = tuple(int(d) for d in p.shape)
    numel = int(p.numel())
    dt_name = str(p.dtype.name)
    if dt_name == "bfloat16":
        return is_cuda, shape, numel, "bfloat16", 2
    if dt_name == "float32":
        return is_cuda, shape, numel, "float32", 4
    if dt_name == "float16":
        return is_cuda, shape, numel, "float16", 2
    raise TypeError(
        f"HostPolyakEMA: unsupported Tensor dtype {dt_name!r} for {name!r}; "
        "expected bfloat16, float32, or float16"
    )


def _np_view_dtype(dtype_tag: str) -> Any:
    if dtype_tag == "bfloat16":
        return np.uint16
    if dtype_tag == "float32":
        return np.float32
    if dtype_tag == "float16":
        return np.float16
    raise ValueError(f"Unknown dtype_tag {dtype_tag!r}")


def _cpu_param_as_ndarray(p: Any, dtype_tag: str) -> np.ndarray:
    """Return a zero-copy NumPy view of a CPU NumPy array or CPU Sleek Tensor."""
    if isinstance(p, np.ndarray):
        return p
    arr = p.numpy()
    want_dt = _np_view_dtype(dtype_tag)
    if arr.dtype != want_dt:
        arr = arr.view(want_dt)
    return arr


class HostPolyakEMA:
    """Zero-GPU-VRAM asynchronous host Polyak / EMA weight averager.

    Parameters
    ----------
    params:
        Mapping of parameter names to contiguous CUDA ``sleek.Tensor``s, CPU ``sleek.Tensor``s,
        or NumPy arrays (``uint16`` for BF16 raw bits, ``float32``, or ``float16``).
    mode:
        Averaging rule:
          - ``"polyak"``: exact online arithmetic tail average (``alpha_k = 1 / k`` across all snapshots).
          - ``"polyak_window"``: rolling arithmetic average over the last ``window_size`` snapshots
            (matches ``C1`` / ``C3`` ``HostPolyakEMA(mode="polyak_window", window_size=300)``).
          - ``"ema"``: exponential moving average (``alpha_1 = 1.0``, ``alpha_k = 1 - beta`` for ``k >= 2``).
          - ``"edm2_power"``: EDM2 power-function EMA (``decay_k = (1 - 1/k)^(gamma + 1)``, with
            ``gamma = edm2_std_to_exp(sigma_rel)``; default ``sigma_rel = 0.10`` matching ``C1``).
    beta:
        EMA decay factor in ``[0.0, 1.0)`` when ``mode="ema"``. Ignored in other modes.
    window_size:
        Rolling window length (>= 1) when ``mode="polyak_window"``.
    sigma_rel:
        Optional EDM2 relative std ``sigma_rel in (0, 1/sqrt(12)]`` when ``mode="edm2_power"``
        (defaults to ``0.10`` if neither ``sigma_rel`` nor ``gamma`` is given).
    gamma:
        Optional EDM2 power exponent ``gamma > 0`` when ``mode="edm2_power"``.
    restore_row_rms:
        When ``True``, restores each 2D non-embedding parameter's row L2 norm to match the live
        model weight ``theta_T`` on ``get_ema_params_f32()`` / ``load_into_gpu_params()``.
    emb_param_names:
        Optional explicit set of embedding parameter names exempt from ``restore_row_rms``
        (defaults to names containing ``wte``, ``wpe``, ``embed``, ``lm_head``, ``tok_emb``, ``pos_emb``).
    start_step:
        Optional step threshold: ``update(step=s)`` is a no-op while ``s < start_step``
        (e.g. ``start_step=3401`` for WSD decay steps ``3401..4000``).
    update_every:
        Snapshot cadence (every ``update_every >= 1`` eligible steps).
    param_names:
        Optional subset/order of parameter names to average (defaults to all keys of ``params``).
    use_background_thread:
        When ``True`` (default), overlaps vectorized FP32 EMA updates on a dedicated CPU thread
        with GPU compute and Copy Engine DtoH transfers.
    pin_memory:
        When ``True`` (default) and ``params`` are on CUDA, allocates double-buffered pinned host
        staging memory via ``sleek.empty(..., device="cpu", pin_memory=True)``.
    max_host_gib:
        Fail-fast ceiling (in GiB, default ``16.0``) on projected peak host RAM footprint
        (FP32 shadow EMA + 2x staging + ``polyak_window`` ring buffer). Prevents silent host OOM
        in 32 GiB containers when ``mode="polyak_window"`` is instantiated with a large
        ``window_size``. Pass ``None`` to disable the guard explicitly.
    """

    def __init__(
        self,
        params: Mapping[str, Any],
        *,
        mode: str = "polyak",
        beta: float = 0.999,
        window_size: int = 300,
        sigma_rel: float | None = None,
        gamma: float | None = None,
        restore_row_rms: bool = False,
        emb_param_names: Sequence[str] | None = None,
        start_step: int = 0,
        update_every: int = 1,
        param_names: Sequence[str] | None = None,
        use_background_thread: bool = True,
        pin_memory: bool = True,
        max_host_gib: float | None = 16.0,
    ) -> None:
        if mode not in ("polyak", "polyak_window", "ema", "edm2_power"):
            raise ValueError(
                f"HostPolyakEMA mode must be 'polyak', 'polyak_window', 'ema', or 'edm2_power', got {mode!r}"
            )
        if not (0.0 <= float(beta) < 1.0):
            raise ValueError(f"HostPolyakEMA beta must be in [0.0, 1.0), got {beta}")
        if int(window_size) < 1:
            raise ValueError(f"HostPolyakEMA window_size must be >= 1, got {window_size}")
        if int(update_every) < 1:
            raise ValueError(f"HostPolyakEMA update_every must be >= 1, got {update_every}")
        if max_host_gib is not None:
            mh = float(max_host_gib)
            if not math.isfinite(mh) or mh <= 0.0:
                raise ValueError(f"HostPolyakEMA max_host_gib must be finite and > 0.0 (or None), got {max_host_gib!r}")

        eff_sigma_rel: float | None = None
        eff_gamma: float | None = None
        if mode == "edm2_power":
            if sigma_rel is not None and gamma is not None:
                s_f = float(sigma_rel)
                g_f = float(gamma)
                g_from_s = edm2_std_to_exp(s_f)
                if not math.isfinite(g_f) or g_f <= 0.0:
                    raise ValueError(f"HostPolyakEMA gamma must be finite and > 0.0, got {gamma!r}")
                if not math.isclose(g_from_s, g_f, rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(
                        f"HostPolyakEMA inconsistent sigma_rel={sigma_rel!r} (gamma={g_from_s:.8g}) and gamma={gamma!r}"
                    )
                eff_sigma_rel, eff_gamma = s_f, g_f
            elif sigma_rel is not None:
                eff_sigma_rel = float(sigma_rel)
                eff_gamma = edm2_std_to_exp(eff_sigma_rel)
            elif gamma is not None:
                eff_gamma = float(gamma)
                if not math.isfinite(eff_gamma) or eff_gamma <= 0.0:
                    raise ValueError(f"HostPolyakEMA gamma must be finite and > 0.0, got {gamma!r}")
                eff_sigma_rel = edm2_exp_to_std(eff_gamma)
            else:
                eff_sigma_rel = _DEFAULT_EDM2_SIGMA_REL
                eff_gamma = edm2_std_to_exp(eff_sigma_rel)

        self.mode = str(mode)
        self.beta = float(beta)
        self.window_size = int(window_size)
        self.sigma_rel: float | None = eff_sigma_rel
        self.gamma: float | None = eff_gamma
        self.restore_row_rms = bool(restore_row_rms)
        self.start_step = int(start_step)
        self.update_every = int(update_every)
        self._use_bg_thread = bool(use_background_thread)
        self._pin_memory = bool(pin_memory)
        self._params: dict[str, Any] = dict(params)
        self.param_names: tuple[str, ...] = (
            tuple(str(nm) for nm in param_names) if param_names is not None else tuple(self._params.keys())
        )
        if not self.param_names:
            raise ValueError("HostPolyakEMA requires at least one parameter")
        self._emb_param_names: frozenset[str] = (
            frozenset(str(nm) for nm in emb_param_names)
            if emb_param_names is not None
            else frozenset(nm for nm in self.param_names if _is_embed_param_name(nm))
        )

        metas: list[_ParamMeta] = []
        is_gpu_flags: list[bool] = []
        cursor = 0
        for nm in self.param_names:
            if nm not in self._params:
                raise KeyError(f"HostPolyakEMA: parameter {nm!r} not found in params")
            is_cuda, shape, numel, dt_tag, itemsize = _inspect_param(nm, self._params[nm])
            is_gpu_flags.append(is_cuda)
            nbytes = numel * itemsize
            off = _align_up(cursor, _STAGING_ALIGN_BYTES)
            metas.append(
                _ParamMeta(
                    name=nm,
                    shape=shape,
                    numel=numel,
                    dtype_tag=dt_tag,
                    itemsize=itemsize,
                    nbytes=nbytes,
                    offset=off,
                )
            )
            cursor = off + nbytes

        if any(is_gpu_flags) and not all(is_gpu_flags):
            raise ValueError("HostPolyakEMA: cannot mix CUDA and CPU parameters in one averager")
        self._is_gpu: bool = bool(is_gpu_flags[0])
        self._metas: tuple[_ParamMeta, ...] = tuple(metas)
        self._meta_by_name: dict[str, _ParamMeta] = {m.name: m for m in self._metas}
        self._staging_buf_bytes: int = max(_STAGING_ALIGN_BYTES, _align_up(cursor, _STAGING_ALIGN_BYTES))
        self.max_host_gib: float | None = float(max_host_gib) if max_host_gib is not None else None

        # Fail-fast projected peak host RAM check BEFORE allocating shadow / staging / ring buffers!
        ema_bytes_est = sum(m.numel * 4 for m in self._metas)
        snap_bytes_est = sum(m.nbytes for m in self._metas)
        win_peak_bytes_est = (
            (ema_bytes_est + self.window_size * snap_bytes_est) if self.mode == "polyak_window" else 0
        )
        self._projected_peak_host_bytes: int = (
            ema_bytes_est + 2 * self._staging_buf_bytes + win_peak_bytes_est
        )
        if self.max_host_gib is not None:
            limit_bytes = int(self.max_host_gib * float(1024**3))
            if self._projected_peak_host_bytes > limit_bytes:
                proj_gib = self._projected_peak_host_bytes / float(1024**3)
                raise MemoryError(
                    f"HostPolyakEMA(mode={self.mode!r}, window_size={self.window_size}) projected peak host RAM "
                    f"{proj_gib:.2f} GiB exceeds max_host_gib={self.max_host_gib:.2f} GiB "
                    f"(ema={ema_bytes_est / float(1024**3):.2f} GiB, "
                    f"staging=2x{self._staging_buf_bytes / float(1024**3):.2f} GiB, "
                    f"window_ring={win_peak_bytes_est / float(1024**3):.2f} GiB). "
                    "Use mode='polyak' when n_snaps <= window_size, reduce window_size, or raise max_host_gib."
                )

        # FP32 shadow EMA buffers strictly in host RAM (0 B GPU VRAM!)
        self._ema_f32: dict[str, np.ndarray] = {
            m.name: np.zeros(m.shape, dtype=np.float32) for m in self._metas
        }
        # Rolling window buffers + running FP32 sum for mode="polyak_window" (0 B GPU VRAM!)
        self._window_bufs: dict[str, collections.deque[np.ndarray]] = (
            {m.name: collections.deque(maxlen=self.window_size) for m in self._metas}
            if self.mode == "polyak_window"
            else {}
        )
        self._window_sum_f32: dict[str, np.ndarray] = (
            {m.name: np.zeros(m.shape, dtype=np.float32) for m in self._metas}
            if self.mode == "polyak_window"
            else {}
        )

        # Double-buffered host staging slots (pinned sleek.empty on GPU mode; plain NumPy on CPU mode)
        self._staging_raw: list[Any] = []
        self._staging_np: list[dict[str, np.ndarray]] = []
        self._slot_dst_ptrs: list[list[int]] = []
        for _slot in range(2):
            if self._is_gpu:
                raw = sleek.empty(
                    (self._staging_buf_bytes,),
                    dtype=sleek.uint8,
                    device="cpu",
                    pin_memory=self._pin_memory,
                )
                base_ptr = int(raw.data_ptr())
                slot_views: dict[str, np.ndarray] = {}
                ptrs: list[int] = []
                for m in self._metas:
                    ptrs.append(base_ptr + m.offset)
                    if m.nbytes > 0:
                        sl = raw[m.offset : m.offset + m.nbytes]
                        slot_views[m.name] = sl.numpy().view(_np_view_dtype(m.dtype_tag)).reshape(m.shape)
                    else:
                        slot_views[m.name] = np.empty(m.shape, dtype=_np_view_dtype(m.dtype_tag))
                self._staging_raw.append(raw)
                self._staging_np.append(slot_views)
                self._slot_dst_ptrs.append(ptrs)
            else:
                raw_np = np.empty((self._staging_buf_bytes,), dtype=np.uint8)
                slot_views = {}
                for m in self._metas:
                    if m.nbytes > 0:
                        sl_np = raw_np[m.offset : m.offset + m.nbytes]
                        slot_views[m.name] = sl_np.view(_np_view_dtype(m.dtype_tag)).reshape(m.shape)
                    else:
                        slot_views[m.name] = np.empty(m.shape, dtype=_np_view_dtype(m.dtype_tag))
                self._staging_raw.append(raw_np)
                self._staging_np.append(slot_views)
                self._slot_dst_ptrs.append([])

        self._copy_sizes: list[int] = [m.nbytes for m in self._metas]
        self._default_src_ptrs: list[int] = (
            [int(self._params[m.name].data_ptr()) for m in self._metas] if self._is_gpu else []
        )

        # Dedicated non-blocking Copy Engine stream + events (GPU mode only; 0 B GPU VRAM!)
        self.copy_stream: Any = None
        self.ev_opt_done: Any = None
        self.ev_dtoh_done: Any = None
        self._ev_dtoh_slots: list[Any] = [None, None]
        self._has_recorded_dtoh: bool = False
        if self._is_gpu:
            self.copy_stream = sleek.cuda.Stream()
            self.ev_opt_done = sleek.cuda.Event(enable_timing=False, blocking=False)
            self._ev_dtoh_slots = [
                sleek.cuda.Event(enable_timing=False, blocking=False),
                sleek.cuda.Event(enable_timing=False, blocking=False),
            ]
            self.ev_dtoh_done = self._ev_dtoh_slots[0]

        self._lock = threading.Lock()
        self._slot_free: list[threading.Event] = [threading.Event(), threading.Event()]
        self._slot_free[0].set()
        self._slot_free[1].set()
        self._next_slot: int = 0
        self._enqueued_samples: int = 0
        self._applied_samples: int = 0
        self._eligible_calls: int = 0
        self._closed: bool = False
        self._worker_error: BaseException | None = None
        self._queue: queue.Queue[tuple[int, Any, int, float] | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        if self._use_bg_thread:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="HostPolyakEMA-worker",
                daemon=True,
            )
            self._worker.start()

    @property
    def is_gpu(self) -> bool:
        return self._is_gpu

    @property
    def gpu_vram_bytes(self) -> int:
        """GPU VRAM footprint in bytes (guaranteed strictly ``0``)."""
        return 0

    @property
    def host_ram_bytes(self) -> int:
        """Current host RAM footprint in bytes (FP32 shadow EMA + 2x staging buffers + active window buffers)."""
        ema_bytes = sum(int(arr.nbytes) for arr in self._ema_f32.values())
        win_bytes = sum(int(arr.nbytes) for arr in self._window_sum_f32.values())
        win_bytes += sum(
            int(item.nbytes) for dq in self._window_bufs.values() for item in dq
        )
        return ema_bytes + 2 * self._staging_buf_bytes + win_bytes

    @property
    def projected_peak_host_ram_bytes(self) -> int:
        """Projected worst-case host RAM footprint in bytes (at full ``window_size`` for ``polyak_window``)."""
        return self._projected_peak_host_bytes

    @property
    def sample_count(self) -> int:
        """Number of parameter snapshots enqueued into the EMA / Polyak average."""
        return self._enqueued_samples

    @property
    def applied_count(self) -> int:
        """Number of parameter snapshots already folded into FP32 host EMA weights."""
        return self._applied_samples

    def _check_open_and_healthy(self) -> None:
        if self._closed:
            raise RuntimeError("HostPolyakEMA has been closed")
        if self._worker_error is not None:
            err = self._worker_error
            self._worker_error = None
            raise RuntimeError(f"HostPolyakEMA background worker failed: {err}") from err

    def _compute_decay_step(self, k: int, decay_step: float | None) -> float:
        if decay_step is not None:
            return float(decay_step)
        if k <= 1:
            return 1.0
        if self.mode == "polyak":
            return 1.0 / float(k)
        if self.mode == "polyak_window":
            return 1.0 / float(min(k, self.window_size))
        if self.mode == "edm2_power":
            assert self.gamma is not None
            decay = (1.0 - 1.0 / float(k)) ** (self.gamma + 1.0)
            return 1.0 - max(0.0, min(1.0, decay))
        return 1.0 - self.beta

    def _apply_staged_slot(self, slot: int, k: int, alpha: float) -> None:
        slot_views = self._staging_np[slot]
        if self.mode == "polyak_window":
            reanchor = (k > self.window_size) and ((k % self.window_size) == 0)
            for m in self._metas:
                if m.numel == 0:
                    continue
                staged = slot_views[m.name]
                dq = self._window_bufs[m.name]
                wsum = self._window_sum_f32[m.name]
                ema = self._ema_f32[m.name]
                x_new = _staged_to_f32(staged, m.dtype_tag)
                evicted = dq[0] if len(dq) == self.window_size else None
                dq.append(staged.copy())
                if reanchor:
                    wsum.fill(0.0)
                    for item in dq:
                        np.add(wsum, _staged_to_f32(item, m.dtype_tag), out=wsum)
                else:
                    if evicted is not None:
                        np.subtract(wsum, _staged_to_f32(evicted, m.dtype_tag), out=wsum)
                    np.add(wsum, x_new, out=wsum)
                np.multiply(wsum, np.float32(1.0 / float(len(dq))), out=ema)
            self._applied_samples = k
            return

        alpha_f32 = np.float32(alpha)
        init_copy = (k == 1) and (alpha >= 1.0)
        for m in self._metas:
            if m.numel == 0:
                continue
            staged = slot_views[m.name]
            ema = self._ema_f32[m.name]
            if m.dtype_tag == "bfloat16":
                x = bf16_u16_to_f32(staged)
                if init_copy:
                    np.copyto(ema, x)
                else:
                    np.subtract(x, ema, out=x)
                    np.multiply(x, alpha_f32, out=x)
                    np.add(ema, x, out=ema)
            elif m.dtype_tag == "float16":
                x = staged.astype(np.float32)
                if init_copy:
                    np.copyto(ema, x)
                else:
                    np.subtract(x, ema, out=x)
                    np.multiply(x, alpha_f32, out=x)
                    np.add(ema, x, out=ema)
            else:
                if init_copy:
                    np.copyto(ema, staged)
                else:
                    diff = staged - ema
                    np.multiply(diff, alpha_f32, out=diff)
                    np.add(ema, diff, out=ema)
        self._applied_samples = k

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            slot, ev_dtoh, k, alpha = item
            try:
                if ev_dtoh is not None:
                    ev_dtoh.synchronize()
                self._apply_staged_slot(slot, k, alpha)
            except BaseException as exc:  # noqa: BLE001
                self._worker_error = exc
            finally:
                self._slot_free[slot].set()
                self._queue.task_done()

    def _extract_gpu_ptrs(self, params: Mapping[str, Any] | None) -> list[int]:
        if params is None or params is self._params:
            return self._default_src_ptrs
        ptrs: list[int] = []
        for m in self._metas:
            t = params[m.name]
            if not getattr(t, "is_cuda", False):
                raise ValueError(f"HostPolyakEMA: expected CUDA tensor for {m.name!r}")
            if hasattr(t, "is_contiguous") and not t.is_contiguous():
                raise ValueError(f"HostPolyakEMA: tensor {m.name!r} must be contiguous")
            if int(t.numel()) != m.numel or str(t.dtype.name) != m.dtype_tag:
                raise ValueError(
                    f"HostPolyakEMA: tensor {m.name!r} mismatch: got numel={t.numel()} dtype={t.dtype.name}, "
                    f"expected numel={m.numel} dtype={m.dtype_tag}"
                )
            ptrs.append(int(t.data_ptr()))
        return ptrs

    def update(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
        stream: Any = None,
        decay_step: float | None = None,
    ) -> bool:
        """Capture current parameters into the async double-buffered Polyak / EMA pipeline.

        Returns ``True`` if a snapshot was captured, or ``False`` if skipped by ``start_step``
        or ``update_every``.
        """
        with self._lock:
            self._check_open_and_healthy()
            if step is not None:
                step_i = int(step)
                if step_i < self.start_step:
                    return False
                if self.update_every > 1 and ((step_i - self.start_step) % self.update_every) != 0:
                    return False
            else:
                idx = self._eligible_calls
                self._eligible_calls += 1
                if self.update_every > 1 and (idx % self.update_every) != 0:
                    return False

            slot = self._next_slot
            self._slot_free[slot].wait()
            self._check_open_and_healthy()

            k = self._enqueued_samples + 1
            alpha = self._compute_decay_step(k, decay_step)
            ev_dtoh: Any = None

            if self._is_gpu:
                src_ptrs = self._extract_gpu_ptrs(params)
                compute_stream = stream if stream is not None else sleek.cuda.current_stream()
                self.ev_opt_done.record(compute_stream)
                self.copy_stream.wait_event(self.ev_opt_done)
                sleek.cuda.memcpy_batch(
                    self._slot_dst_ptrs[slot],
                    src_ptrs,
                    self._copy_sizes,
                    stream=self.copy_stream,
                )
                ev_dtoh = self._ev_dtoh_slots[slot]
                ev_dtoh.record(self.copy_stream)
                self.ev_dtoh_done = ev_dtoh
                self._has_recorded_dtoh = True
            else:
                src_map = self._params if params is None else params
                slot_views = self._staging_np[slot]
                for m in self._metas:
                    if m.numel == 0:
                        continue
                    src_arr = _cpu_param_as_ndarray(src_map[m.name], m.dtype_tag)
                    if src_arr.shape != m.shape:
                        raise ValueError(
                            f"HostPolyakEMA: shape mismatch for {m.name!r}: got {src_arr.shape}, expected {m.shape}"
                        )
                    np.copyto(slot_views[m.name], src_arr)

            self._enqueued_samples = k
            self._next_slot = slot ^ 1

            if self._use_bg_thread:
                self._slot_free[slot].clear()
                self._queue.put((slot, ev_dtoh, k, alpha))
            else:
                if ev_dtoh is not None:
                    ev_dtoh.synchronize()
                self._apply_staged_slot(slot, k, alpha)
            return True

    def wait_dtoh_on_stream(self, stream: Any = None) -> None:
        """Insert a non-blocking GPU stream wait for the latest DtoH batch copy (optional anti-WAR fence)."""
        if (not self._is_gpu) or (not self._has_recorded_dtoh) or (self.ev_dtoh_done is None):
            return
        target_stream = stream if stream is not None else sleek.cuda.current_stream()
        target_stream.wait_event(self.ev_dtoh_done)

    def wait_idle(self) -> None:
        """Block until all queued DtoH transfers and background CPU EMA updates have completed."""
        if self._use_bg_thread:
            self._queue.join()
        if self._worker_error is not None:
            err = self._worker_error
            self._worker_error = None
            raise RuntimeError(f"HostPolyakEMA background worker failed: {err}") from err

    def _snapshot_live_f32_host(
        self,
        live_params: Mapping[str, Any] | None,
        *,
        stream: Any = None,
    ) -> dict[str, np.ndarray]:
        """Fetch live parameters into host FP32 arrays (0 B extra GPU VRAM; caller holds lock & wait_idle)."""
        src_map = self._params if live_params is None else live_params
        if self._is_gpu:
            src_ptrs = self._extract_gpu_ptrs(src_map)
            eff_stream = stream if stream is not None else self.copy_stream
            if stream is None:
                cur_st = sleek.cuda.current_stream()
                self.ev_opt_done.record(cur_st)
                self.copy_stream.wait_event(self.ev_opt_done)
            sleek.cuda.memcpy_batch(
                self._slot_dst_ptrs[0],
                src_ptrs,
                self._copy_sizes,
                stream=eff_stream,
            )
            if eff_stream is not None:
                eff_stream.synchronize()
            else:
                sleek.cuda.synchronize()
            slot_views = self._staging_np[0]
            return {
                m.name: _staged_to_f32(slot_views[m.name], m.dtype_tag)
                for m in self._metas
                if len(m.shape) == 2 and (m.name not in self._emb_param_names) and m.numel > 0
            }
        out: dict[str, np.ndarray] = {}
        for m in self._metas:
            if len(m.shape) == 2 and (m.name not in self._emb_param_names) and m.numel > 0:
                src_arr = _cpu_param_as_ndarray(src_map[m.name], m.dtype_tag)
                out[m.name] = _staged_to_f32(src_arr, m.dtype_tag)
        return out

    def _eval_shadow_f32(
        self,
        m: _ParamMeta,
        live_2d: Mapping[str, np.ndarray] | None,
        *,
        copy: bool,
    ) -> np.ndarray:
        ema = self._ema_f32[m.name]
        if (
            live_2d is None
            or len(m.shape) != 2
            or (m.name in self._emb_param_names)
            or m.numel == 0
            or (m.name not in live_2d)
        ):
            return ema.copy() if copy else ema
        live_f32 = live_2d[m.name]
        live_norm = np.linalg.norm(live_f32, axis=-1, keepdims=True)
        avg_norm = np.linalg.norm(ema, axis=-1, keepdims=True)
        safe_avg = np.maximum(avg_norm, np.float32(1e-12))
        scale = np.where(
            np.isfinite(live_norm) & (avg_norm > 1e-12),
            live_norm / safe_avg,
            np.float32(1.0),
        )
        return (ema * scale).astype(np.float32, copy=False)

    def get_ema_params_f32(
        self,
        *,
        copy: bool = True,
        restore_row_rms: bool | None = None,
        live_params: Mapping[str, Any] | None = None,
        stream: Any = None,
    ) -> dict[str, np.ndarray]:
        """Wait for idle and return host FP32 EMA / Polyak parameter arrays (with optional ``restore_row_rms``)."""
        with self._lock:
            self._check_open_and_healthy()
            self.wait_idle()
            do_rms = self.restore_row_rms if restore_row_rms is None else bool(restore_row_rms)
            live_2d = (
                self._snapshot_live_f32_host(live_params, stream=stream)
                if (do_rms and self._enqueued_samples > 0)
                else None
            )
            return {
                m.name: self._eval_shadow_f32(m, live_2d, copy=copy)
                for m in self._metas
            }

    def load_into_gpu_params(
        self,
        target_params: Mapping[str, Any] | None = None,
        *,
        stream: Any = None,
        sync: bool = True,
        restore_row_rms: bool | None = None,
        live_params: Mapping[str, Any] | None = None,
    ) -> None:
        """Copy the host FP32 EMA / Polyak weights into target GPU (or CPU) parameters with 0 B extra GPU VRAM."""
        with self._lock:
            self._check_open_and_healthy()
            self.wait_idle()
            if self._enqueued_samples <= 0:
                raise RuntimeError("HostPolyakEMA has no samples yet; call update() before load_into_gpu_params()")

            dst_map = self._params if target_params is None else target_params
            first_dst = dst_map[self.param_names[0]]
            dst_is_gpu = bool(getattr(first_dst, "is_cuda", False))
            do_rms = self.restore_row_rms if restore_row_rms is None else bool(restore_row_rms)
            live_2d = (
                self._snapshot_live_f32_host(
                    self._params if live_params is None else live_params,
                    stream=stream,
                )
                if do_rms
                else None
            )

            if dst_is_gpu:
                if not self._is_gpu:
                    raise RuntimeError(
                        "HostPolyakEMA initialized on CPU cannot HtoD-batch into CUDA params directly; "
                        "use get_ema_params_f32() or initialize with CUDA params"
                    )
                dst_ptrs = self._extract_gpu_ptrs(dst_map)
                slot_views = self._staging_np[0]
                for m in self._metas:
                    if m.numel == 0:
                        continue
                    ema = self._eval_shadow_f32(m, live_2d, copy=False)
                    if m.dtype_tag == "bfloat16":
                        np.copyto(slot_views[m.name], f32_to_bf16_u16(ema).reshape(m.shape))
                    elif m.dtype_tag == "float16":
                        np.copyto(slot_views[m.name], ema.astype(np.float16))
                    else:
                        np.copyto(slot_views[m.name], ema)
                eff_stream = stream if stream is not None else self.copy_stream
                sleek.cuda.memcpy_batch(
                    dst_ptrs,
                    self._slot_dst_ptrs[0],
                    self._copy_sizes,
                    stream=eff_stream,
                )
                if sync:
                    if eff_stream is not None:
                        eff_stream.synchronize()
                    else:
                        sleek.cuda.synchronize()
                elif (eff_stream is not None) and (self.copy_stream is not None) and (eff_stream is not self.copy_stream):
                    self.copy_stream.wait_stream(eff_stream)
                return

            # CPU target copy path (NumPy arrays or CPU Sleek Tensors)
            for m in self._metas:
                if m.numel == 0:
                    continue
                ema = self._eval_shadow_f32(m, live_2d, copy=False)
                dst_arr = _cpu_param_as_ndarray(dst_map[m.name], m.dtype_tag)
                if dst_arr.shape != m.shape:
                    raise ValueError(
                        f"HostPolyakEMA: destination shape mismatch for {m.name!r}: "
                        f"got {dst_arr.shape}, expected {m.shape}"
                    )
                if m.dtype_tag == "bfloat16":
                    np.copyto(dst_arr, f32_to_bf16_u16(ema).reshape(m.shape))
                elif m.dtype_tag == "float16":
                    np.copyto(dst_arr, ema.astype(np.float16))
                else:
                    np.copyto(dst_arr, ema)

    load_into_params = load_into_gpu_params

    def reset(self) -> None:
        """Wait for idle, zero all FP32 EMA shadow weights, and reset sample counters."""
        with self._lock:
            self._check_open_and_healthy()
            self.wait_idle()
            for arr in self._ema_f32.values():
                arr.fill(0.0)
            for dq in self._window_bufs.values():
                dq.clear()
            for arr in self._window_sum_f32.values():
                arr.fill(0.0)
            self._enqueued_samples = 0
            self._applied_samples = 0
            self._eligible_calls = 0
            self._next_slot = 0
            self._has_recorded_dtoh = False

    def close(self) -> None:
        """Idempotently flush pending updates, stop the background worker thread, and release host buffers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            self._worker = None
        if worker is not None:
            self._queue.put(None)
            self._queue.join()
            worker.join(timeout=10.0)
        self._window_bufs.clear()
        self._window_sum_f32.clear()
        self._staging_np.clear()
        self._staging_raw.clear()
        self._slot_dst_ptrs.clear()
        self._ev_dtoh_slots = [None, None]
        self.ev_opt_done = None
        self.ev_dtoh_done = None
        self.copy_stream = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


__all__ = ["HostPolyakEMA", "edm2_exp_to_std", "edm2_std_to_exp"]
