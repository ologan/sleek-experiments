# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-launch CUDA 13.5 ``WHILE`` conditional graph runner with 2-step zero-copy ping-pong.

Eliminates per-loop CPU-GPU halting synchronizations by wrapping the recurrent Transformer
core inside a single CUDA ``CU_GRAPH_COND_TYPE_WHILE`` graph:

  - **Core API preference**: automatically prefers ``sleek.graph.conditional.PredicateWhileRunner``
    when available (checked via ``hasattr``), falling back cleanly to our self-contained pure-PTX 8.8
    ``while_flag_step_ptx`` controllers (``looped_while_flag_init``, ``looped_while_flag_step``,
    ``looped_set_cond_from_flag``) composed via public ``sleek.cuda.GraphBuilder``.
  - **2-step zero-copy ping-pong (``unroll_k=2``)**: captures ``even_graph`` (``h0 -> h1``) and
    ``odd_graph`` (``h1 -> h0``) gated by an inner CUDA ``IF`` conditional node, cutting conditional
    dispatch overhead (~50 us/iter) in half while guaranteeing **strictly zero** legacy
    ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes (avoiding the CUDA 13.5 driver ``620.85.02`` segfault).
  - **Single-step mode (``unroll_k=1``)**: pairs with fused ``convergence_halt(..., copy_back=True)``
    so state copy-back occurs inside the reduction kernel (again zero ``MEMCPY`` nodes).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from ptx_helpers import (
    convergence_halt,
    convergence_halt_ref_f64,
    ouro_exit_gate,
    while_flag_step_ptx,
)

__all__ = [
    "LoopedWhileRunner",
    "WhileSimulationResult",
    "assert_no_legacy_memcpy",
    "has_core_predicate_while_runner",
    "simulate_while_loop_f64",
]


def has_core_predicate_while_runner() -> bool:
    """True when ``sleek.graph.conditional.PredicateWhileRunner`` is shipped by core Sleek."""
    import sleek.graph.conditional as scond

    return hasattr(scond, "PredicateWhileRunner")


def assert_no_legacy_memcpy(graph: Any, *, label: str = "body_graph") -> None:
    """Refuse legacy ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes inside CUDA 13.5 ``WHILE`` child graphs."""
    summary = graph.node_summary()
    n_memcpy = int(summary.get("memcpy", 0))
    if n_memcpy > 0:
        raise RuntimeError(
            f"LoopedWhileRunner: {label} contains {n_memcpy} legacy CU_GRAPH_NODE_TYPE_MEMCPY node(s), "
            f"which triggers a driver crash inside CUDA 13.5 WHILE conditional bodies. Use unroll_k=2 "
            f"ping-pong or fused copy_back=True kernels (zero MEMCPY nodes)."
        )


def _load_while_flag_kernels(target: str | None = None) -> tuple[Any, Any, Any]:
    from sleek.ptx import compile_ptx_to_cubin, get_native_kernel, resolve_target

    eff_t = str(resolve_target(target))

    def _compile() -> bytes:
        cubin, _st = compile_ptx_to_cubin(while_flag_step_ptx(eff_t), target=eff_t, allow_spill=False, lint=True)
        return cubin

    k_init = get_native_kernel("looped_while", ("init", eff_t), "looped_while_flag_init", _compile)
    k_step = get_native_kernel("looped_while", ("step", eff_t), "looped_while_flag_step", _compile)
    k_if = get_native_kernel("looped_while", ("set_if", eff_t), "looped_set_cond_from_flag", _compile)
    return k_init, k_step, k_if


class LoopedWhileRunner:
    """Single-launch GPU-predicated ``WHILE`` runner for Looped Transformers (``unroll_k in {1, 2}``).

    When ``unroll_k == 1`` and core ``sleek.graph.conditional.PredicateWhileRunner`` is available,
    delegates directly to it; otherwise builds the exact pure-PTX 8.8 conditional graph using
    public ``sleek.cuda.GraphBuilder`` (including zero-copy 2-step ping-pong ``WHILE + inner IF``
    when ``unroll_k == 2``).
    """

    def __init__(
        self,
        even_graph: Any,
        *,
        continue_flag: Any,
        odd_graph: Any = None,
        unroll_k: int = 2,
        step_idx: Any = None,
        target: str | None = None,
        stream: Any = None,
    ) -> None:
        import sleek
        from sleek import cuda
        from sleek.ptx import resolve_stream

        if unroll_k not in (1, 2):
            raise ValueError(f"LoopedWhileRunner: unroll_k must be 1 or 2, got {unroll_k}")
        if unroll_k == 2 and odd_graph is None:
            raise ValueError("LoopedWhileRunner: unroll_k=2 ping-pong requires both even_graph and odd_graph")

        assert_no_legacy_memcpy(even_graph, label="even_graph")
        if odd_graph is not None:
            assert_no_legacy_memcpy(odd_graph, label="odd_graph")

        self.unroll_k = int(unroll_k)
        self.continue_flag = continue_flag
        self.step_idx = step_idx
        self._state = sleek.zeros((2,), dtype=sleek.int32, device="cuda")  # [steps_left, iters_executed]
        self._core_runner = None
        self.built = None

        # Prefer core sleek.graph.conditional.PredicateWhileRunner when present for unroll_k == 1
        if self.unroll_k == 1 and has_core_predicate_while_runner():
            import sleek.graph.conditional as scond

            self._core_runner = scond.PredicateWhileRunner(
                even_graph,
                continue_flag=continue_flag,
                step_idx=step_idx,
                init_flag=True,
                stream=stream,
            )
            return

        k_init, k_step, k_set_if = _load_while_flag_kernels(target)
        step_idx_ptr = 0 if step_idx is None else int(step_idx.data_ptr())

        gb = cuda.GraphBuilder()
        n_while, h_while, while_bodies = gb.add_conditional_node(
            "while", num_bodies=1, default_value=0, assign_default=False
        )
        n_init, _ = gb.add_kernel_node(
            k_init.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", int(continue_flag.data_ptr())),
                ("u64", int(self._state.data_ptr())),
                ("u64", step_idx_ptr),
            ],
        )
        gb.add_edge(n_init, n_while)

        body = while_bodies[0]
        if self.unroll_k == 1:
            n_step_graph = body.add_child_graph_node(even_graph)
            body.add_kernel_node(
                k_step.func,
                (1, 1, 1),
                (1, 1, 1),
                [
                    ("u64", h_while),
                    ("u64", int(continue_flag.data_ptr())),
                    ("u64", int(self._state.data_ptr())),
                    ("u64", step_idx_ptr),
                ],
                deps=[n_step_graph],
            )
        else:
            # 2-step zero-copy ping-pong:
            #   even_graph (h0 -> h1) -> step_counter(h_while) -> set_if(h_if) ->
            #   IF(h_if) { odd_graph (h1 -> h0) -> step_counter(h_while) }
            n_even = body.add_child_graph_node(even_graph)
            n_cnt1, _ = body.add_kernel_node(
                k_step.func,
                (1, 1, 1),
                (1, 1, 1),
                [
                    ("u64", h_while),
                    ("u64", int(continue_flag.data_ptr())),
                    ("u64", int(self._state.data_ptr())),
                    ("u64", step_idx_ptr),
                ],
                deps=[n_even],
            )
            n_if, h_if, if_bodies = body.add_conditional_node(
                "if", num_bodies=1, default_value=0, assign_default=False
            )
            n_set_if, _ = body.add_kernel_node(
                k_set_if.func,
                (1, 1, 1),
                (1, 1, 1),
                [
                    ("u64", h_if),
                    ("u64", int(continue_flag.data_ptr())),
                    ("u64", int(self._state.data_ptr())),
                ],
                deps=[n_cnt1],
            )
            body.add_edge(n_set_if, n_if)

            if_body = if_bodies[0]
            n_odd = if_body.add_child_graph_node(odd_graph)
            if_body.add_kernel_node(
                k_step.func,
                (1, 1, 1),
                (1, 1, 1),
                [
                    ("u64", h_while),
                    ("u64", int(continue_flag.data_ptr())),
                    ("u64", int(self._state.data_ptr())),
                    ("u64", step_idx_ptr),
                ],
                deps=[n_odd],
            )

        keep = [k_init, k_step, k_set_if, self._state, continue_flag, even_graph]
        if odd_graph is not None:
            keep.append(odd_graph)
        if step_idx is not None:
            keep.append(step_idx)
        gb.keep_objects(*keep)

        eff_s = resolve_stream(stream=stream)
        self.built = gb.instantiate()
        with cuda.stream(eff_s):
            self.built.upload()

    def launch(self, max_steps: int, *, init_continue: int = 1, stream: Any = None) -> None:
        """Queue up to ``max_steps`` recurrent iterations in ONE single ``cuGraphLaunch`` (zero host sync)."""
        import sleek
        from sleek import cuda
        from sleek.ptx import resolve_stream

        n = int(max_steps)
        if n <= 0:
            return
        if self._core_runner is not None:
            eff_s = resolve_stream(stream=stream)
            with cuda.stream(eff_s):
                self.continue_flag.fill_(1 if init_continue else 0)
            self._core_runner.launch(n, stream=eff_s)
            return

        init_state = np.array([n, 0], dtype=np.int32)
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self.continue_flag.fill_(1 if init_continue else 0)
            self._state.copy_(sleek.from_numpy(init_state))
            self.built.launch()

    def run(self, max_steps: int, *, init_continue: int = 1, stream: Any = None) -> int:
        """Execute up to ``max_steps`` iterations in one launch, sync once at end, return executed steps."""
        from sleek import cuda
        from sleek.ptx import resolve_stream

        n = int(max_steps)
        if n <= 0:
            return 0
        eff_s = resolve_stream(stream=stream)
        if self._core_runner is not None:
            with cuda.stream(eff_s):
                self.continue_flag.fill_(1 if init_continue else 0)
            return int(self._core_runner.run(n, stream=eff_s))
        self.launch(n, init_continue=init_continue, stream=eff_s)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        return int(self._state.cpu().numpy()[1])

    def final_buffer_index(self, iters_executed: int) -> int:
        """Return ``0`` (``h0``) or ``1`` (``h1``) holding the final state after ``iters_executed`` steps."""
        if self.unroll_k == 1:
            return 0
        return int(iters_executed) & 1

    @classmethod
    def capture_for_model(
        cls,
        model: Any,
        *,
        h0: Any,
        h1: Any,
        x_prelude: Any,
        kv_state: Any,
        page_table: Any,
        kv_lens: Any,
        ws: Any,
        h_scratch: Any,
        halt_mode: str = "convergence",
        tol_sq: float = 1e-6,
        exit_threshold: float | None = None,
        unroll_k: int = 2,
        split_k: int = 1,
        target: str | None = None,
        stream: Any = None,
    ) -> tuple[LoopedWhileRunner, dict[str, Any]]:
        """Capture Prelude-anchored Recurrent Core into a single-launch ``LoopedWhileRunner``."""
        import sleek
        from sleek import cuda

        if halt_mode not in ("fixed", "convergence", "ouro_gate"):
            raise ValueError(f"halt_mode must be 'fixed', 'convergence', or 'ouro_gate', got {halt_mode!r}")
        if model.cfg.kv_mode == "per_step":
            raise ValueError(
                "LoopedWhileRunner requires shared KV ('shared_terminal' or 'looped_mla') so all loop "
                "iterations address identical static KV pool pointers inside the captured WHILE body."
            )

        B = int(h0.shape[0])
        st = cuda.Stream() if stream is None else stream
        continue_flag = sleek.full((1,), 1, dtype=sleek.int32, device="cuda")
        metric_out = sleek.zeros((1,), dtype=sleek.float32, device="cuda")
        metric_dummy_flag = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        cum_prob = sleek.zeros((B,), dtype=sleek.float32, device="cuda")
        active_mask = sleek.full((B,), 1, dtype=sleek.int32, device="cuda")
        eff_thr = model.cfg.early_exit_threshold if exit_threshold is None else float(exit_threshold)

        def _emit_step(src_buf: Any, dst_buf: Any, *, copy_back: bool) -> None:
            model.forward_core_step(
                src_buf,
                x_prelude,
                dst_buf,
                kv_state,
                page_table,
                kv_lens,
                ws=ws,
                h_scratch=h_scratch,
                step_idx=0,
                split_k=split_k,
                target=target,
                stream=st,
            )
            if halt_mode == "convergence":
                convergence_halt(
                    dst_buf,
                    src_buf,
                    continue_flag,
                    tol_sq=tol_sq,
                    metric_out=metric_out,
                    copy_back=copy_back,
                    target=target,
                    stream=st,
                )
            elif halt_mode == "ouro_gate":
                ouro_exit_gate(
                    dst_buf,
                    model.w_exit_gate,
                    cum_prob,
                    active_mask,
                    continue_flag,
                    b_gate=model.b_exit_gate,
                    threshold=eff_thr,
                    target=target,
                    stream=st,
                )
                if copy_back:
                    convergence_halt(
                        dst_buf,
                        src_buf,
                        metric_dummy_flag,
                        tol_sq=0.0,
                        copy_back=True,
                        target=target,
                        stream=st,
                    )
            elif copy_back:
                convergence_halt(
                    dst_buf,
                    src_buf,
                    metric_dummy_flag,
                    tol_sq=0.0,
                    copy_back=True,
                    target=target,
                    stream=st,
                )

        # Warmup outside capture so all PTX kernels are loaded and cached
        with cuda.stream(st):
            _emit_step(h0, h1, copy_back=(unroll_k == 1))
            if unroll_k == 2:
                _emit_step(h1, h0, copy_back=False)
            st.synchronize()

        even_g = cuda.CUDAGraph()
        with cuda.graph(even_g, stream=st):
            _emit_step(h0, h1, copy_back=(unroll_k == 1))

        odd_g = None
        if unroll_k == 2:
            odd_g = cuda.CUDAGraph()
            with cuda.graph(odd_g, stream=st):
                _emit_step(h1, h0, copy_back=False)

        runner = cls(
            even_g,
            continue_flag=continue_flag,
            odd_graph=odd_g,
            unroll_k=unroll_k,
            target=target,
            stream=st,
        )
        aux = {
            "continue_flag": continue_flag,
            "metric_out": metric_out,
            "cum_prob": cum_prob,
            "active_mask": active_mask,
            "dummy_flag": metric_dummy_flag,
            "even_graph": even_g,
            "odd_graph": odd_g,
        }
        return runner, aux


# ---------------------------------------------------------------------------
# Pure-CPU Reference Simulator for WHILE + 2-Step Ping-Pong Semantics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WhileSimulationResult:
    """Exact CPU simulation result of ``LoopedWhileRunner`` (for ``unroll_k in {1, 2}``)."""

    final_state: np.ndarray
    iters_executed: int
    while_dispatches: int
    final_buffer: str  # "h0" or "h1"
    ratios: tuple[float, ...]
    mem_copies: int = 0


def simulate_while_loop_f64(
    h_init: np.ndarray,
    step_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    max_steps: int,
    unroll_k: int = 2,
    tol_sq: float = 0.0,
    init_continue: int = 1,
    halt_fn: Callable[[np.ndarray, np.ndarray, int], tuple[int, float]] | None = None,
) -> WhileSimulationResult:
    """Exact CPU float64 mirror of ``LoopedWhileRunner`` verifying ``unroll_k=1`` and ``unroll_k=2``.

    Faithfully mirrors ``looped_while_flag_init``, ``looped_while_flag_step``, and
    ``looped_set_cond_from_flag`` (including 0-step exit, odd/even early exit, zero-copy
    ping-pong buffer selection, and amortized ``WHILE`` dispatch count).
    """
    if unroll_k not in (1, 2):
        raise ValueError(f"unroll_k must be 1 or 2, got {unroll_k}")

    h0 = np.asarray(h_init, dtype=np.float64).copy()
    h1 = np.zeros_like(h0)
    steps_left = int(max_steps)
    iters_done = 0
    dispatches = 0
    cont_flag = 1 if init_continue else 0
    ratios: list[float] = []

    def _eval_halt(curr: np.ndarray, prev: np.ndarray, step_idx: int) -> tuple[int, float]:
        if halt_fn is not None:
            return halt_fn(curr, prev, step_idx)
        return convergence_halt_ref_f64(curr, prev, tol_sq=tol_sq)

    # Entry guard: looped_while_flag_init
    while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0

    while while_cond != 0:
        dispatches += 1
        if unroll_k == 1:
            h1 = np.asarray(step_fn(h0, iters_done), dtype=np.float64)
            cont_flag, ratio = _eval_halt(h1, h0, iters_done)
            ratios.append(ratio)
            h0 = h1.copy()  # Fused in-kernel copy_back=True (0 MEMCPY nodes)
            iters_done += 1
            steps_left -= 1
            while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0
        else:
            # Even half-step: h0 -> h1
            h1 = np.asarray(step_fn(h0, iters_done), dtype=np.float64)
            cont_flag, ratio = _eval_halt(h1, h0, iters_done)
            ratios.append(ratio)
            iters_done += 1
            steps_left -= 1
            while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0
            if_cond = while_cond

            # Inner IF: odd half-step h1 -> h0
            if if_cond != 0:
                h0 = np.asarray(step_fn(h1, iters_done), dtype=np.float64)
                cont_flag, ratio2 = _eval_halt(h0, h1, iters_done)
                ratios.append(ratio2)
                iters_done += 1
                steps_left -= 1
                while_cond = 1 if (steps_left > 0 and cont_flag != 0) else 0

    final_buf_name = "h0" if (unroll_k == 1 or (iters_done % 2 == 0)) else "h1"
    final_state = h0.copy() if final_buf_name == "h0" else h1.copy()
    return WhileSimulationResult(
        final_state=final_state,
        iters_executed=iters_done,
        while_dispatches=dispatches,
        final_buffer=final_buf_name,
        ratios=tuple(ratios),
        mem_copies=0,
    )
