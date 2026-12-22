# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU verification suite for the Peled-POR-Verified Persistent Blackwell Decode Megakernel.

Runs 100% on CPU ($0.00, zero GPU execution, strictly zero PyTorch under ``SLEEK_DSL_BLOCK=torch``):
  1. Zero-PyTorch & public-API-only AST guard (zero ``torch`` and zero ``sleek._*`` imports).
  2. ``SmTaskGraph`` compilation, flat ``int32[num_tasks, 8]`` + ``int32[num_events]`` invariants,
     deterministic SHA-256, and Peled-POR verification across tiny / SmolLM / Llama-1B scales.
  3. Static verifier negative tests (cross-SM cycle, mixed intra/inter-SM cycle, self-deadlock,
     under-signaled event barrier, over-signaled barrier, threshold mismatch, unproduced event,
     WW & RW data-race hazards, persistent co-residency overflow).
  4. Independent pure-NumPy ``float64`` multi-layer decode oracle equivalence across layer counts,
     SM counts, GQA ratios, decode positions, and randomized SM interleaving schedules.
  5. Pure-PTX 8.8 CPU preflight across ``sm_120a``, ``sm_100f``, and ``sm_103f`` verifying ``0 B``
     stack spills, ``sleek_ptx`` ``fence_lint`` + PDL checks, and `.gpu` acquire/release pairing
     (plus negative PTX mutation tests proving the auditor catches broken synchronization).
  6. Air-gapped ``run_modal.build_bundle`` & ``bench.run_cpu_preflight`` CPU smoke tests.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek_ptx
from sleek.ptx import compile_ptx_to_cubin

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import bench  # noqa: E402
import run_modal  # noqa: E402
from oracle import (  # noqa: E402
    make_random_decode_inputs,
    make_random_weights,
    reference_decode_f64,
    rel_l2_error,
    simulate_compiled_task_graph_f64,
)
from ptx_megakernel import (  # noqa: E402
    BLACKWELL_TARGETS,
    audit_megakernel_ptx,
    audit_pdl_baseline_ptx,
    baseline_pdl_kernels_ptx,
    megakernel_decode_ptx,
    preflight_compile_all,
)
from task_graph import (  # noqa: E402
    DESC_OP_CODE,
    TASK_BARRIER_EVENT,
    TASK_GEMV_O,
    TASK_GEMV_QKV,
    TASK_OP_NAMES,
    TASK_RMSNORM,
    TASK_ROPE_ATTN,
    TASK_SWIGLU_MLP,
    DecodeModelConfig,
    MemRegion,
    SmTaskGraph,
    TaskGraphVerificationError,
    build_decode_task_graph,
)

# ===========================================================================
# 1. Zero-PyTorch & Zero Private sleek._* Import Guard
# ===========================================================================


def test_zero_pytorch_and_public_sleek_apis_only() -> None:
    """Every Python module in megakernel-blackwell is strictly torch-free and uses public sleek.* APIs only."""
    assert "torch" not in sys.modules

    py_files = sorted(PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 6

    forbidden: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "torch" or name.startswith("torch."):
                        forbidden.append(f"{path.name}: import {name}")
                    if name.startswith("sleek._"):
                        forbidden.append(f"{path.name}: import {name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "torch" or mod.startswith("torch."):
                    forbidden.append(f"{path.name}: from {mod} import ...")
                if mod.startswith("sleek._"):
                    forbidden.append(f"{path.name}: from {mod} import ...")
                if mod == "sleek":
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            forbidden.append(f"{path.name}: from sleek import {alias.name}")
    assert not forbidden, f"Forbidden imports detected: {forbidden}"


# ===========================================================================
# 2. SmTaskGraph Compilation, Flat Table Invariants & Peled-POR Verification
# ===========================================================================


@pytest.mark.parametrize("num_layers", [1, 2, 4])
@pytest.mark.parametrize("num_sms", [1, 4, 8, 16])
def test_decode_task_graph_compile_and_verify(num_layers: int, num_sms: int) -> None:
    """Compiled SmTaskGraph has exact flat int32 layout, covers all opcodes, and passes Peled-POR."""
    cfg = DecodeModelConfig.tiny(num_layers=num_layers)
    graph = build_decode_task_graph(cfg, num_sms=num_sms, insert_layer_barriers=True)
    compiled = graph.compile(verify=True, run_por=True)

    assert compiled.verification.passed is True
    assert compiled.verification.por_ran is True
    assert compiled.verification.por_states_explored > 0
    assert compiled.verification.data_race_pairs_checked > 0

    assert compiled.task_descriptors.dtype == np.int32
    assert compiled.task_descriptors.shape == (compiled.num_tasks, 8)
    assert compiled.event_thresholds.dtype == np.int32
    assert compiled.event_thresholds.shape == (compiled.num_events,)
    assert compiled.sm_task_offsets.dtype == np.int32
    assert compiled.sm_task_offsets.shape == (num_sms + 1,)
    assert int(compiled.sm_task_offsets[0]) == 0
    assert int(compiled.sm_task_offsets[-1]) == compiled.num_tasks
    assert np.all(np.diff(compiled.sm_task_offsets) >= 0)

    present_ops = set(int(x) for x in compiled.task_descriptors[:, DESC_OP_CODE])
    expected_ops = {TASK_RMSNORM, TASK_GEMV_QKV, TASK_ROPE_ATTN, TASK_GEMV_O, TASK_SWIGLU_MLP}
    if num_layers > 1:
        expected_ops.add(TASK_BARRIER_EVENT)
    assert expected_ops.issubset(present_ops), (present_ops, expected_ops)
    assert present_ops.issubset(set(TASK_OP_NAMES.keys()))

    # Compilation & SHA-256 fingerprint are strictly deterministic
    compiled_2 = build_decode_task_graph(cfg, num_sms=num_sms, insert_layer_barriers=True).compile(verify=True)
    assert compiled.sha256 == compiled_2.sha256
    assert np.array_equal(compiled.task_descriptors, compiled_2.task_descriptors)
    assert np.array_equal(compiled.event_thresholds, compiled_2.event_thresholds)
    assert np.array_equal(compiled.sm_task_offsets, compiled_2.sm_task_offsets)


def test_peled_por_scales_to_datacenter_blackwell_presets() -> None:
    """Peled-POR collapses exponential SM interleaving spaces to linear state exploration on SmolLM & Llama-1B."""
    for cfg, nsms in (
        (DecodeModelConfig.smollm_135m_scale(num_layers=8), 32),
        (DecodeModelConfig.llama_1b_scale(num_layers=16), 64),
    ):
        compiled = build_decode_task_graph(cfg, num_sms=nsms).compile(verify=True, run_por=True)
        rep = compiled.verification
        assert rep.passed is True
        assert rep.por_ran is True
        # Full interleaving state space exceeds 10^50; Peled-POR explores O(num_tasks) states!
        assert rep.full_state_space_log10 > 30.0
        assert rep.por_states_explored <= compiled.num_tasks * 2 + 16
        assert rep.por_ample_singleton_steps > 0


# ===========================================================================
# 3. Static Verifier Negative Tests (Catching Deadlocks/Livelocks/Races on CPU)
# ===========================================================================


def test_verifier_rejects_cyclic_cross_sm_event_dependency() -> None:
    """Injected 2-SM cyclic event dependency (SM0 waits ev1 -> sig ev0; SM1 waits ev0 -> sig ev1) is caught."""
    g = SmTaskGraph(num_sms=2)
    ev0 = g.add_event(1, name="ev0")
    ev1 = g.add_event(1, name="ev1")
    g.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, wait_event_id=ev1, wait_threshold=1, signal_event_id=ev0)
    g.add_task(sm_id=1, op_code=TASK_BARRIER_EVENT, wait_event_id=ev0, wait_threshold=1, signal_event_id=ev1)

    with pytest.raises(TaskGraphVerificationError) as exc:
        g.verify()
    assert exc.value.reason_code == "CYCLE_DETECTED"
    assert isinstance(exc.value.witness, list) and len(exc.value.witness) >= 3


def test_verifier_rejects_mixed_intra_sm_and_cross_sm_deadlock_cycle() -> None:
    """Injected mixed program-order + event-sync cycle across 2 SMs is caught before GPU launch."""
    g = SmTaskGraph(num_sms=2)
    ev_a = g.add_event(1, name="ev_a")
    ev_b = g.add_event(1, name="ev_b")
    # SM 0: waits on ev_b BEFORE signaling ev_a
    g.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, wait_event_id=ev_b, wait_threshold=1)
    g.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, signal_event_id=ev_a)
    # SM 1: waits on ev_a BEFORE signaling ev_b
    g.add_task(sm_id=1, op_code=TASK_BARRIER_EVENT, wait_event_id=ev_a, wait_threshold=1)
    g.add_task(sm_id=1, op_code=TASK_BARRIER_EVENT, signal_event_id=ev_b)

    with pytest.raises(TaskGraphVerificationError) as exc:
        g.verify()
    assert exc.value.reason_code == "CYCLE_DETECTED"


def test_verifier_rejects_self_deadlock_task() -> None:
    """A task waiting on the same event it signals is immediately rejected."""
    g = SmTaskGraph(num_sms=1)
    ev = g.add_event(1, name="self_ev")
    g.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, wait_event_id=ev, wait_threshold=1, signal_event_id=ev)

    with pytest.raises(TaskGraphVerificationError) as exc:
        g.verify()
    assert exc.value.reason_code == "CYCLE_DETECTED"


def test_verifier_rejects_under_signaled_event_barrier() -> None:
    """Under-signaled event barrier (expects 4 producers, only 3 signal it) fails with UNDER_SIGNALED_EVENT."""
    g = SmTaskGraph(num_sms=4)
    ev = g.add_event(4, name="missing_producer")
    for sm in range(3):  # Only 3 of 4 SMs signal ev!
        g.add_task(sm_id=sm, op_code=TASK_BARRIER_EVENT, signal_event_id=ev)
    g.add_task(sm_id=3, op_code=TASK_BARRIER_EVENT, wait_event_id=ev, wait_threshold=4)

    with pytest.raises(TaskGraphVerificationError) as exc:
        g.verify()
    assert exc.value.reason_code == "UNDER_SIGNALED_EVENT"
    assert exc.value.witness["expected"] == 4
    assert exc.value.witness["actual"] == 3


def test_verifier_rejects_over_signaled_and_threshold_mismatch_and_unproduced() -> None:
    """Event conservation catches over-signaling, partial-threshold races, and unproduced events."""
    # Over-signaled
    g_over = SmTaskGraph(num_sms=3)
    ev_o = g_over.add_event(2, name="over_ev")
    for sm in range(3):
        g_over.add_task(sm_id=sm, op_code=TASK_BARRIER_EVENT, signal_event_id=ev_o)
    with pytest.raises(TaskGraphVerificationError) as exc_o:
        g_over.verify()
    assert exc_o.value.reason_code == "OVER_SIGNALED_EVENT"

    # Partial threshold mismatch (event has 2 producers, consumer waits on threshold=1)
    g_mis = SmTaskGraph(num_sms=2)
    ev_m = g_mis.add_event(2, name="partial_ev")
    g_mis.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, signal_event_id=ev_m)
    g_mis.add_task(sm_id=1, op_code=TASK_BARRIER_EVENT, signal_event_id=ev_m)
    g_mis.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, wait_event_id=ev_m, wait_threshold=1)
    with pytest.raises(TaskGraphVerificationError) as exc_m:
        g_mis.verify()
    assert exc_m.value.reason_code == "THRESHOLD_MISMATCH"

    # Unproduced event
    g_unp = SmTaskGraph(num_sms=1)
    ev_u = g_unp.add_event(1, name="orphan_ev")
    g_unp.add_task(sm_id=0, op_code=TASK_BARRIER_EVENT, wait_event_id=ev_u, wait_threshold=1)
    with pytest.raises(TaskGraphVerificationError) as exc_u:
        g_unp.verify()
    assert exc_u.value.reason_code == "UNPRODUCED_EVENT"


def test_verifier_rejects_concurrent_memory_data_races_and_coresidency_overflow() -> None:
    """Transitive happens-before checker rejects unordered WW/RW overlaps, and co-residency guard works."""
    # Unordered Write-Write overlap across SM 0 and SM 1
    g_ww = SmTaskGraph(num_sms=2)
    g_ww.add_task(
        sm_id=0,
        op_code=TASK_GEMV_QKV,
        tile_start=0,
        tile_count=32,
        writes=(MemRegion("qkv_buf", 0, 32),),
    )
    g_ww.add_task(
        sm_id=1,
        op_code=TASK_GEMV_QKV,
        tile_start=16,
        tile_count=32,
        writes=(MemRegion("qkv_buf", 16, 48),),
    )
    with pytest.raises(TaskGraphVerificationError) as exc_ww:
        g_ww.verify()
    assert exc_ww.value.reason_code == "DATA_RACE_HAZARD"
    assert exc_ww.value.witness["kind"] == "WW"

    # Unordered Read-Write overlap across SM 0 and SM 1
    g_rw = SmTaskGraph(num_sms=2)
    g_rw.add_task(
        sm_id=0,
        op_code=TASK_RMSNORM,
        tile_start=0,
        tile_count=64,
        writes=(MemRegion("norm_buf", 0, 64),),
    )
    g_rw.add_task(
        sm_id=1,
        op_code=TASK_GEMV_QKV,
        tile_start=0,
        tile_count=32,
        reads=(MemRegion("norm_buf", 0, 64),),
        writes=(MemRegion("qkv_buf", 0, 32),),
    )
    with pytest.raises(TaskGraphVerificationError) as exc_rw:
        g_rw.verify()
    assert exc_rw.value.reason_code == "DATA_RACE_HAZARD"
    assert exc_rw.value.witness["kind"] == "RW"

    # Persistent co-residency guard
    cfg = DecodeModelConfig.tiny(num_layers=1)
    g_big = build_decode_task_graph(cfg, num_sms=148)
    with pytest.raises(TaskGraphVerificationError) as exc_co:
        g_big.verify(max_hardware_sms=70)
    assert exc_co.value.reason_code == "CO_RESIDENCY_EXCEEDED"


# ===========================================================================
# 4. Independent NumPy float64 Multi-Layer Decode Oracle Equivalence
# ===========================================================================


@pytest.mark.parametrize(
    ("num_layers", "num_heads", "num_kv_heads", "head_dim", "num_sms", "seq_pos", "barriers"),
    [
        (1, 4, 2, 32, 1, 0, True),
        (2, 4, 2, 32, 4, 7, True),
        (3, 8, 2, 32, 8, 15, True),
        (2, 4, 4, 32, 6, 31, False),
        (4, 4, 2, 32, 16, 11, True),
    ],
)
def test_compiled_task_graph_exact_f64_oracle_equivalence(
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_sms: int,
    seq_pos: int,
    barriers: bool,
) -> None:
    """Flat compiled SmTaskGraph matches independent float64 multi-layer decode oracle to machine precision."""
    cfg = DecodeModelConfig(
        num_layers=num_layers,
        hidden_size=num_heads * head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=num_heads * head_dim * 2,
        max_seq_len=64,
    )
    compiled = build_decode_task_graph(cfg, num_sms=num_sms, insert_layer_barriers=barriers).compile(verify=True)

    weights = make_random_weights(cfg, seed=101 + num_layers, quantize_bf16=False)
    inputs = make_random_decode_inputs(cfg, seq_pos=seq_pos, seed=202 + num_sms, quantize_bf16=False)

    ref = reference_decode_f64(
        cfg,
        inputs["x_in"],
        weights,
        inputs["k_cache"],
        inputs["v_cache"],
        seq_pos=seq_pos,
        cos_table=inputs["cos_table"],
        sin_table=inputs["sin_table"],
    )

    # Verify exact float64 equivalence across FIFO, reverse-SM, and randomized SM interleavings!
    for sched_name, seed in (("fifo", 0), ("reverse_sm", 0), ("random", 11), ("random", 99)):
        sim = simulate_compiled_task_graph_f64(
            compiled,
            cfg,
            inputs["x_in"],
            weights,
            inputs["k_cache"],
            inputs["v_cache"],
            seq_pos=seq_pos,
            cos_table=inputs["cos_table"],
            sin_table=inputs["sin_table"],
            schedule=sched_name,
            seed=seed,
            bf16_round=False,
        )
        assert sim["tasks_executed"] == compiled.num_tasks
        assert np.array_equal(sim["event_counts"], compiled.event_thresholds)
        assert np.max(np.abs(sim["x_out"] - ref["x_out"])) < 1e-12
        assert np.max(np.abs(sim["k_cache"] - ref["k_cache"])) < 1e-12
        assert np.max(np.abs(sim["v_cache"] - ref["v_cache"])) < 1e-12


def test_compiled_task_graph_bf16_simulation_tracks_f64_oracle() -> None:
    """BF16-quantized SmTaskGraph simulation tracks float64 oracle tightly across 4 layers and multiple SMs."""
    cfg = DecodeModelConfig.tiny(num_layers=4)
    compiled_1 = build_decode_task_graph(cfg, num_sms=1).compile(verify=True)
    compiled_8 = build_decode_task_graph(cfg, num_sms=8).compile(verify=True)

    weights = make_random_weights(cfg, seed=77, quantize_bf16=True)
    inputs = make_random_decode_inputs(cfg, seq_pos=19, seed=88, quantize_bf16=True)
    ref = reference_decode_f64(
        cfg,
        inputs["x_in"],
        weights,
        inputs["k_cache"],
        inputs["v_cache"],
        seq_pos=19,
        cos_table=inputs["cos_table"],
        sin_table=inputs["sin_table"],
    )

    sim_1 = simulate_compiled_task_graph_f64(
        compiled_1, cfg, inputs["x_in"], weights, inputs["k_cache"], inputs["v_cache"],
        seq_pos=19, cos_table=inputs["cos_table"], sin_table=inputs["sin_table"], bf16_round=True,
    )
    sim_8 = simulate_compiled_task_graph_f64(
        compiled_8, cfg, inputs["x_in"], weights, inputs["k_cache"], inputs["v_cache"],
        seq_pos=19, cos_table=inputs["cos_table"], sin_table=inputs["sin_table"],
        schedule="random", seed=55, bf16_round=True,
    )
    # SM count invariance: 1-SM and 8-SM BF16 simulations produce bit-identical outputs!
    assert np.array_equal(sim_1["x_out"], sim_8["x_out"])
    assert rel_l2_error(sim_8["x_out"], ref["x_out"]) < 0.025


# ===========================================================================
# 5. Pure-PTX 8.8 CPU Preflight (0 B Spills + fence_lint + Acq/Rel Pairing)
# ===========================================================================


@pytest.mark.parametrize("target", BLACKWELL_TARGETS)
def test_ptx_megakernel_and_pdl_baselines_zero_spill_and_audited(target: str) -> None:
    """Megakernel and all 5 PDL baselines compile with 0 B stack spills & clean lint on sm_120a/100f/103f."""
    mk_ptx = megakernel_decode_ptx(target)
    audit = audit_megakernel_ptx(mk_ptx)
    assert audit["passed"] is True, audit
    assert audit["ptx_version"] == "8.8"
    assert audit["ptx_target"] == target
    assert audit["fence_lint_verdict"] in ("pass", "vacuous")
    assert audit["fence_lint_diagnostics"] == 0
    assert audit["ld_acquire_gpu_count"] == 2
    assert audit["atom_release_gpu_count"] == 2
    assert audit["relaxed_global_atomic_count"] == 0
    assert audit["cta_bar_sync_count"] >= 4

    cubin, st = compile_ptx_to_cubin(mk_ptx, target=target, allow_spill=False, lint=True)
    assert len(cubin) > 0
    assert int(st.get("stack_bytes", 0)) == 0, st
    assert int(st.get("spill_stores", 0)) == 0, st
    assert int(st.get("spill_loads", 0)) == 0, st
    assert int(st.get("regs", 0)) > 0, st
    assert int(st.get("smem_bytes", 0)) == 1056, st

    # All 5 PDL baseline kernels pass SLK-PDL-001/002 + 0 B stack spills
    for kname, b_ptx in baseline_pdl_kernels_ptx(target).items():
        b_audit = audit_pdl_baseline_ptx(b_ptx)
        assert b_audit["passed"] is True, (target, kname, b_audit)
        b_cubin, b_st = compile_ptx_to_cubin(b_ptx, target=target, allow_spill=False, lint=True)
        assert len(b_cubin) > 0
        assert int(b_st.get("stack_bytes", 0)) == 0, (target, kname, b_st)
        assert int(b_st.get("spill_stores", 0)) == 0, (target, kname, b_st)
        assert int(b_st.get("spill_loads", 0)) == 0, (target, kname, b_st)


def test_ptx_auditor_negative_controls_catch_broken_memory_ordering() -> None:
    """Negative controls: removing .acquire.gpu, .release.gpu, bar.sync, or griddepcontrol.wait FAILS audit."""
    good_mk = megakernel_decode_ptx("sm_100f")
    assert audit_megakernel_ptx(good_mk)["passed"] is True

    # 1. Downgrade acquire spin-wait to relaxed global load
    bad_acq = good_mk.replace("ld.acquire.gpu.global.s32", "ld.global.s32")
    res_acq = audit_megakernel_ptx(bad_acq)
    assert res_acq["passed"] is False
    assert any("ld.acquire.gpu.global.s32" in v for v in res_acq["violations"])

    # 2. Downgrade release atomic signal to relaxed global atomic
    bad_rel = good_mk.replace("atom.release.gpu.global.add.s32", "atom.global.add.s32")
    res_rel = audit_megakernel_ptx(bad_rel)
    assert res_rel["passed"] is False
    assert res_rel["relaxed_global_atomic_count"] == 2

    # 3. Strip CTA bar.sync 0 framing
    bad_bar = good_mk.replace("bar.sync 0;", "// stripped")
    res_bar = audit_megakernel_ptx(bad_bar)
    assert res_bar["passed"] is False
    assert any("bar.sync 0" in v for v in res_bar["violations"])

    # 4. Strip griddepcontrol.wait from PDL baseline -> sleek_ptx SLK-PDL-001 catches it!
    good_pdl = baseline_pdl_kernels_ptx("sm_100f")["sleek_baseline_gemv_pdl"]
    assert audit_pdl_baseline_ptx(good_pdl)["passed"] is True
    bad_pdl = good_pdl.replace("griddepcontrol.wait;", "// stripped")
    res_pdl = audit_pdl_baseline_ptx(bad_pdl)
    assert res_pdl["passed"] is False
    assert any(d["rule_id"] == "SLK-PDL-001" for d in res_pdl["diagnostics"])

    # Confirm sleek_ptx reports clean on unmodified megakernel directly
    reps = sleek_ptx.lint_text(good_mk)
    assert sleek_ptx.verdict(reps, strict=True) in ("pass", "vacuous")


# ===========================================================================
# 6. CPU Harness & Air-Gapped Modal Bundle Smoke Tests ($0.00, No GPU)
# ===========================================================================


def test_preflight_helper_and_airgapped_modal_bundle(tmp_path: Path) -> None:
    """bench.run_cpu_preflight and run_modal.build_bundle succeed cleanly on CPU with 0 B spills."""
    pre = bench.run_cpu_preflight(presets=("tiny",), targets=("sm_100f",))
    assert pre["torch_imported"] is False
    assert pre["ptx_preflight"]["sm_100f"]["megakernel"]["stack_bytes"] == 0
    assert pre["task_graphs"]["tiny"]["verification"]["passed"] is True

    # Build air-gapped sm_100f bundle in temporary directory
    bdir = tmp_path / "modal_bundle_test"
    meta = run_modal.build_bundle(bdir, target="sm_100f")
    assert meta["target"] == "sm_100f"
    assert meta["cubin_files"] == 6  # 1 megakernel + 5 PDL baseline kernels
    assert meta["total_cubin_bytes"] > 0
    assert (bdir / "bundle_meta.json").is_file()
    assert (bdir / "pkg" / "sleek" / "__init__.py").is_file()
    assert (bdir / "pkg" / "sleek_ptx" / "__init__.py").is_file()
    assert list((bdir / "pkg" / "sleek").glob("*.so")), "Expected staged native .so inside pkg/sleek"

    # Full cross-target preflight helper sanity check
    all_res = preflight_compile_all()
    assert set(all_res.keys()) == set(BLACKWELL_TARGETS)
