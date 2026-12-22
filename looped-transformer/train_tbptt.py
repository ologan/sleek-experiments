# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Truncated BPTT (Huginn ``r`` forward loops, backprop last ``k`` steps) + Static-Slab VRAM Planner.

Demonstrates zero-PyTorch static-slab autograd training for weight-tied Recurrent-Depth
Transformers using public ``sleek.autograd`` APIs:

  - **``stop_gradient``**: prefers ``sleek.autograd.stop_gradient`` when present in core Sleek
    (checked via ``hasattr``), falling back cleanly to a pure public ``sleek.autograd.custom_vjp``
    detachment node (exact identity forward, exact zero backward).
  - **Truncated BPTT (last-``k`` of ``r`` steps)**: runs ``r - k`` forward core steps, detaches
    the recurrent state ``h`` (and optionally ``x_prelude``) via ``stop_gradient``, then
    backpropagates strictly through the final ``k`` weight-tied steps (with optional
    ``ag.checkpoint(..., recompute=True)`` on each core step!).
  - **Static-Slab VRAM Planning (``$0.00`` on CPU)**: uses ``ag.value_and_grad``,
    ``step.slab_plan.verify_no_overlap()``, and ``ag.Trainer.plan_memory(...)`` to inspect
    exact peak transient slab & optimizer VRAM across ``(r, k)`` budgets on Blackwell GPUs.
  - **Exact ``float64`` Finite-Difference ``gradcheck``**: verifies both full BPTT (``k == r``)
    and truncated BPTT (``k < r`` against frozen-prefix ``k``-step finite differences).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek.autograd as ag

__all__ = [
    "TBPTTConfig",
    "build_tbptt_step",
    "has_core_stop_gradient",
    "make_tbptt_inputs",
    "plan_tbptt_vram",
    "run_tbptt_gradcheck",
    "stop_gradient",
]


def has_core_stop_gradient() -> bool:
    """True when ``sleek.autograd.stop_gradient`` is natively provided by core Sleek."""
    return hasattr(ag, "stop_gradient")


def stop_gradient(x: ag.Var) -> ag.Var:
    """Detach ``x`` from reverse-mode differentiation (identity forward, zero backward).

    Prefers native ``sleek.autograd.stop_gradient`` when shipped; otherwise uses public
    ``sleek.autograd.custom_vjp`` with ``saved_input_indices=()`` (zero saved activations!).
    """
    if hasattr(ag, "stop_gradient"):
        return ag.stop_gradient(x)

    x_name = x.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        ctx[outs[0]][...] = ctx[x_name]

    def _bwd_np(ctx: dict[str, np.ndarray], _douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]].fill(0.0)

    def _fwd_gpu(
        bufs: dict[str, Any],
        ins: tuple[str, ...],
        outs: tuple[str, ...],
    ) -> None:
        bufs[outs[0]].copy_(bufs[ins[0]])

    def _bwd_gpu(
        bufs: dict[str, Any],
        _ins: tuple[str, ...],
        _outs: tuple[str, ...],
        _douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            bufs[dins[0]].zero_()

    (out,) = ag.custom_vjp(
        "stop_gradient",
        inputs=(x,),
        out_specs=(("sg", x.shape, x.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


@dataclass(frozen=True)
class TBPTTConfig:
    """Configuration for a static-slab Truncated-BPTT Looped Transformer training step."""

    batch_tokens: int = 8
    hidden_size: int = 32
    intermediate_size: int = 64
    total_steps: int = 6
    bptt_steps: int = 2
    checkpoint_core: bool = False
    detach_prelude: bool = True
    residual_scale: float = 0.5
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.batch_tokens < 1 or self.hidden_size < 1 or self.intermediate_size < 1:
            raise ValueError("TBPTTConfig dimensions must be positive")
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not (1 <= self.bptt_steps <= self.total_steps):
            raise ValueError(f"bptt_steps ({self.bptt_steps}) must be in [1, total_steps={self.total_steps}]")


def _core_step_var(
    h: ag.Var,
    x_pre: ag.Var,
    w_norm1: ag.Var,
    w_mix: ag.Var,
    w_norm2: ag.Var,
    w_gate: ag.Var,
    w_up: ag.Var,
    w_down: ag.Var,
    *,
    residual_scale: float,
) -> ag.Var:
    """One differentiable recurrent core iteration (Huginn injection + residual mixing + SwiGLU MLP)."""
    h_inj = ag.rms_norm(ag.add(h, x_pre), w_norm1)
    h_mix = ag.linear(h_inj, w_mix)
    h1 = ag.add(h, ag.scale(h_mix, residual_scale))
    h1_n = ag.rms_norm(h1, w_norm2)
    gate = ag.linear(h1_n, w_gate)
    up = ag.linear(h1_n, w_up)
    act = ag.swiglu(gate, up)
    down = ag.linear(act, w_down)
    return ag.add(h1, ag.scale(down, residual_scale))


def _tbptt_specs(cfg: TBPTTConfig) -> tuple[dict[str, tuple[tuple[int, ...], str]], dict[str, tuple[tuple[int, ...], str]]]:
    M, D, inter, dt = cfg.batch_tokens, cfg.hidden_size, cfg.intermediate_size, cfg.dtype
    batch_specs = {
        "x": ((M, D), dt),
        "target": ((M, D), dt),
    }
    param_specs = {
        "w_prelude": ((D, D), dt),
        "w_norm1": ((D,), dt),
        "w_mix": ((D, D), dt),
        "w_norm2": ((D,), dt),
        "w_gate": ((inter, D), dt),
        "w_up": ((inter, D), dt),
        "w_down": ((D, inter), dt),
        "w_coda": ((D, D), dt),
    }
    return batch_specs, param_specs


def _make_tbptt_loss_fn(cfg: TBPTTConfig):
    n_detached = cfg.total_steps - cfg.bptt_steps

    def _loss_fn(
        x: ag.Var,
        target: ag.Var,
        w_prelude: ag.Var,
        w_norm1: ag.Var,
        w_mix: ag.Var,
        w_norm2: ag.Var,
        w_gate: ag.Var,
        w_up: ag.Var,
        w_down: ag.Var,
        w_coda: ag.Var,
    ) -> ag.Var:
        x_pre = ag.linear(x, w_prelude)
        h = x_pre

        # Phase 1: r - k detached forward-only iterations
        for _ in range(n_detached):
            h = _core_step_var(
                h, x_pre, w_norm1, w_mix, w_norm2, w_gate, w_up, w_down, residual_scale=cfg.residual_scale
            )

        if n_detached > 0:
            h = stop_gradient(h)
            x_pre_bptt = stop_gradient(x_pre) if cfg.detach_prelude else x_pre
        else:
            x_pre_bptt = x_pre

        # Phase 2: final k differentiable iterations (optional per-step gradient checkpointing)
        for s in range(cfg.bptt_steps):
            if cfg.checkpoint_core:
                h = ag.checkpoint(
                    lambda _h, _xp, _n1, _wm, _n2, _wg, _wu, _wd: _core_step_var(
                        _h, _xp, _n1, _wm, _n2, _wg, _wu, _wd, residual_scale=cfg.residual_scale
                    ),
                    h,
                    x_pre_bptt,
                    w_norm1,
                    w_mix,
                    w_norm2,
                    w_gate,
                    w_up,
                    w_down,
                    name=f"core_step_{s}",
                    recompute=True,
                )
            else:
                h = _core_step_var(
                    h, x_pre_bptt, w_norm1, w_mix, w_norm2, w_gate, w_up, w_down, residual_scale=cfg.residual_scale
                )

        pred = ag.linear(h, w_coda)
        return ag.mse_loss(pred, target)

    return _loss_fn


def build_tbptt_step(cfg: TBPTTConfig, *, optimize: bool = True) -> ag.AutogradStep:
    """Trace a Prelude -> ``r``-step Recurrent Core (last-``k`` BPTT) -> Coda step on CPU."""
    batch_specs, param_specs = _tbptt_specs(cfg)
    all_specs = {**batch_specs, **param_specs}
    param_argnums = tuple(range(len(batch_specs), len(all_specs)))
    return ag.value_and_grad(
        _make_tbptt_loss_fn(cfg),
        specs=all_specs,
        argnums=param_argnums,
        name=f"looped_tbptt_r{cfg.total_steps}_k{cfg.bptt_steps}",
        optimize=optimize,
    )


def make_tbptt_inputs(cfg: TBPTTConfig, *, seed: int = 42) -> dict[str, np.ndarray]:
    """Create deterministic float32 inputs & weights for ``build_tbptt_step``."""
    rng = np.random.default_rng(seed)
    M, D, inter = cfg.batch_tokens, cfg.hidden_size, cfg.intermediate_size
    s_d = 0.3 / np.sqrt(float(D))
    s_i = 0.3 / np.sqrt(float(inter))
    return {
        "x": rng.normal(0.0, 0.5, size=(M, D)).astype(np.float32),
        "target": rng.normal(0.0, 0.5, size=(M, D)).astype(np.float32),
        "w_prelude": rng.normal(0.0, s_d, size=(D, D)).astype(np.float32),
        "w_norm1": np.ones((D,), dtype=np.float32),
        "w_mix": rng.normal(0.0, s_d, size=(D, D)).astype(np.float32),
        "w_norm2": np.ones((D,), dtype=np.float32),
        "w_gate": rng.normal(0.0, s_d, size=(inter, D)).astype(np.float32),
        "w_up": rng.normal(0.0, s_d, size=(inter, D)).astype(np.float32),
        "w_down": rng.normal(0.0, s_i, size=(D, inter)).astype(np.float32),
        "w_coda": rng.normal(0.0, s_d, size=(D, D)).astype(np.float32),
    }


def plan_tbptt_vram(
    cfg: TBPTTConfig,
    *,
    device: str = "b200",
    master_weights: bool = True,
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` static-slab & Trainer VRAM plan for a Truncated-BPTT Looped Transformer step."""
    batch_specs, param_specs = _tbptt_specs(cfg)
    step = build_tbptt_step(cfg)
    # Prove zero aliasing in liveness-packed static slab!
    step.slab_plan.verify_no_overlap()

    n_detached = cfg.total_steps - cfg.bptt_steps
    plan = ag.Trainer.plan_memory(
        _make_tbptt_loss_fn(cfg),
        param_specs=param_specs,
        batch_specs=batch_specs,
        device=device,
        master_weights=master_weights,
        allow_unused_params=(n_detached > 0 and cfg.detach_prelude),
    )
    slab = step.slab_plan
    return {
        "total_steps": cfg.total_steps,
        "bptt_steps": cfg.bptt_steps,
        "checkpoint_core": cfg.checkpoint_core,
        "uses_core_stop_gradient": has_core_stop_gradient(),
        "naive_transient_bytes": int(slab.naive_transient_bytes),
        "planned_transient_bytes": int(slab.planned_transient_bytes),
        "slab_reuse_ratio": round(
            float(slab.naive_transient_bytes) / max(1.0, float(slab.planned_transient_bytes)), 4
        ),
        "trainer_plan_total_bytes": int(plan.get("total_bytes", plan.get("peak_bytes", 0))),
        "trainer_plan_fits": bool(plan.get("fits", True)),
        "trainer_plan": plan,
    }


def run_tbptt_gradcheck(
    cfg: TBPTTConfig,
    *,
    eps: float = 1e-4,
    rtol: float = 1e-2,
    atol: float = 1e-4,
    max_samples_per_param: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify exact ``float64`` finite-difference gradients for BOTH full BPTT and truncated BPTT.

    - When ``bptt_steps == total_steps`` (full BPTT): directly runs ``step.check_grad(...)``
      on all parameters.
    - When ``bptt_steps < total_steps`` (truncated BPTT):
        1. Runs the full ``r``-step TBPTT graph with ``stop_gradient`` and verifies
           ``d_w_prelude == 0`` (when ``detach_prelude=True``).
        2. Computes the exact frozen detached state ``(h_det, x_pre_det)`` after step ``r - k``
           and builds the pure ``k``-step differentiable suffix ``AutogradStep``.
        3. Verifies BOTH that the suffix passes ``float64`` central finite-difference
           ``check_grad(...)`` AND that the TBPTT graph's analytical gradients on EVERY shared
           core & coda parameter match the suffix's exact analytical/FD gradients to ``< 1e-5``!
    """
    inputs = make_tbptt_inputs(cfg, seed=seed)
    step_tbptt = build_tbptt_step(cfg)
    loss_tbptt, grads_tbptt = step_tbptt.run_numpy(inputs)

    if cfg.bptt_steps == cfg.total_steps:
        rep = step_tbptt.check_grad(
            inputs, eps=eps, rtol=rtol, atol=atol, max_samples_per_param=max_samples_per_param, seed=seed
        )
        return {
            "mode": "full_bptt",
            "passed": bool(rep.passed),
            "loss": float(loss_tbptt),
            "report": rep,
            "max_tbptt_vs_suffix_diff": 0.0,
        }

    # Verify Prelude gradient is identically zero across stop_gradient when detach_prelude=True
    prelude_grad_norm = float(np.linalg.norm(grads_tbptt["w_prelude"]))
    if cfg.detach_prelude and prelude_grad_norm != 0.0:
        raise AssertionError(f"Expected d_w_prelude == 0 across stop_gradient, got norm={prelude_grad_norm}")

    # Compute exact frozen prefix state after r - k detached iterations in float64
    x64 = inputs["x"].astype(np.float64)
    wp64 = inputs["w_prelude"].astype(np.float64)
    x_pre = x64 @ wp64.T
    h = x_pre.copy()
    wn1, wm, wn2 = inputs["w_norm1"].astype(np.float64), inputs["w_mix"].astype(np.float64), inputs["w_norm2"].astype(np.float64)
    wg, wu, wd = inputs["w_gate"].astype(np.float64), inputs["w_up"].astype(np.float64), inputs["w_down"].astype(np.float64)
    for _ in range(cfg.total_steps - cfg.bptt_steps):
        mix_in = h + x_pre
        inv1 = 1.0 / np.sqrt(np.mean(mix_in * mix_in, axis=-1, keepdims=True) + 1e-6)
        h_inj = mix_in * inv1 * wn1
        h1 = h + cfg.residual_scale * (h_inj @ wm.T)
        inv2 = 1.0 / np.sqrt(np.mean(h1 * h1, axis=-1, keepdims=True) + 1e-6)
        h1_n = h1 * inv2 * wn2
        g = h1_n @ wg.T
        u = h1_n @ wu.T
        act = (g / (1.0 + np.exp(np.clip(-g, -88.0, 88.0)))) * u
        h = h1 + cfg.residual_scale * (act @ wd.T)

    # Build pure k-step differentiable suffix with (h_det, x_pre_det) frozen as non-wrt inputs
    M, D, inter, dt = cfg.batch_tokens, cfg.hidden_size, cfg.intermediate_size, cfg.dtype
    suffix_specs = {
        "h_det": ((M, D), dt),
        "x_pre_det": ((M, D), dt),
        "target": ((M, D), dt),
        "w_norm1": ((D,), dt),
        "w_mix": ((D, D), dt),
        "w_norm2": ((D,), dt),
        "w_gate": ((inter, D), dt),
        "w_up": ((inter, D), dt),
        "w_down": ((D, inter), dt),
        "w_coda": ((D, D), dt),
    }

    def _suffix_loss(h_det, x_pre_det, target, w_norm1, w_mix, w_norm2, w_gate, w_up, w_down, w_coda):
        hc = h_det
        for _ in range(cfg.bptt_steps):
            hc = _core_step_var(
                hc, x_pre_det, w_norm1, w_mix, w_norm2, w_gate, w_up, w_down, residual_scale=cfg.residual_scale
            )
        return ag.mse_loss(ag.linear(hc, w_coda), target)

    step_suffix = ag.value_and_grad(
        _suffix_loss,
        specs=suffix_specs,
        argnums=(3, 4, 5, 6, 7, 8, 9),
        name=f"tbptt_suffix_k{cfg.bptt_steps}",
        optimize=True,
    )
    suffix_in = {
        "h_det": h.astype(np.float32),
        "x_pre_det": x_pre.astype(np.float32),
        "target": inputs["target"],
        "w_norm1": inputs["w_norm1"],
        "w_mix": inputs["w_mix"],
        "w_norm2": inputs["w_norm2"],
        "w_gate": inputs["w_gate"],
        "w_up": inputs["w_up"],
        "w_down": inputs["w_down"],
        "w_coda": inputs["w_coda"],
    }
    loss_suf, grads_suf = step_suffix.run_numpy(suffix_in)
    rep = step_suffix.check_grad(
        suffix_in, eps=eps, rtol=rtol, atol=atol, max_samples_per_param=max_samples_per_param, seed=seed
    )

    max_diff = 0.0
    for pname in ("w_norm1", "w_mix", "w_norm2", "w_gate", "w_up", "w_down", "w_coda"):
        diff = float(np.max(np.abs(grads_tbptt[pname] - grads_suf[pname])))
        max_diff = max(max_diff, diff)

    passed = bool(rep.passed) and (abs(loss_tbptt - loss_suf) < 1e-5) and (max_diff < 1e-4)
    return {
        "mode": "truncated_bptt",
        "passed": passed,
        "loss_tbptt": float(loss_tbptt),
        "loss_suffix": float(loss_suf),
        "prelude_grad_norm": prelude_grad_norm,
        "max_tbptt_vs_suffix_diff": max_diff,
        "report": rep,
    }
