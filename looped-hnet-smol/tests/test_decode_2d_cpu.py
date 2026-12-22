# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU + gated GPU test suite for Phase 2B Flat Depth-1 ``IF`` + Gated ``WHILE`` 2-D Adaptive Byte Decoder.

Runs 100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``) on public ``sleek.*`` APIs only.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import decode_2d as d2

# ---------------------------------------------------------------------------
# CPU-Only Tests (-m "not gpu")
# ---------------------------------------------------------------------------


def _ast_forbidden_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "torch" or name.startswith(("torch.", "sleek._")):
                    bad.append(name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch" or mod.startswith(("torch.", "sleek._")):
                bad.append(mod)
            if mod == "sleek":
                for alias in node.names:
                    if alias.name.startswith("_"):
                        bad.append(f"sleek.{alias.name}")
    return bad


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    """Hard invariant: zero ``torch`` and zero private ``sleek._*`` imports in decoder and tests."""
    for path in (PROJECT_DIR / "decode_2d.py", Path(__file__).resolve()):
        assert _ast_forbidden_imports(path) == [], f"Forbidden imports in {path}"
    assert "torch" not in sys.modules


def test_all_ptx_kernels_zero_spill_clean_lint_all_4_targets() -> None:
    """Every PTX kernel compiles with ``0 B`` stack/spills & ``0`` lint errors across all 4 targets."""
    report = d2.compile_all_decode_2d_ptx(d2.PTX_TARGETS)
    assert len(report) == 15
    for kname, per_target in report.items():
        assert tuple(per_target.keys()) == d2.PTX_TARGETS
        for tgt, st in per_target.items():
            assert st["cubin_bytes"] > 0, f"{kname} on {tgt} empty cubin"
            assert st["stack_bytes"] == 0, f"{kname} on {tgt} spilled {st['stack_bytes']} B stack"
            assert st["spill_stores"] == 0, f"{kname} on {tgt} had {st['spill_stores']} spill stores"
            assert st["spill_loads"] == 0, f"{kname} on {tgt} had {st['spill_loads']} spill loads"


def test_staged_conditional_plan_flat_depth_1_both_stages() -> None:
    """Prove strict ``max_conditional_depth == 1``, zero ``MEMCPY``, zero nested conditionals."""
    # 1-stage: 4 flat stages (child -> while -> if -> child)
    cfg1 = d2.decode2d_1stage_gpu(r_max=4)
    plan1 = d2.plan_decode_2d_graph(cfg1)
    assert len(plan1.stages) == 4
    assert [st.resolved_kind for st in plan1.stages] == ["child", "while", "if", "child"]
    assert plan1.max_conditional_depth == 1
    assert plan1.num_while_stages == 1
    assert plan1.num_if_stages == 1
    assert plan1.num_unconditional_stages == 2
    assert plan1.expected_parent_nodes.get("memcpy", 0) == 0
    assert plan1.expected_parent_nodes["conditional"] == 2
    assert plan1.expected_parent_nodes["child_graph"] == 2

    # 2-stage: 6 flat stages (child -> if -> while -> if -> if -> child)
    cfg2 = d2.decode2d_2stage_gpu(r_max=4)
    plan2 = d2.plan_decode_2d_graph(cfg2)
    assert len(plan2.stages) == 6
    assert [st.resolved_kind for st in plan2.stages] == ["child", "if", "while", "if", "if", "child"]
    assert plan2.max_conditional_depth == 1
    assert plan2.num_while_stages == 1
    assert plan2.num_if_stages == 3
    assert plan2.num_unconditional_stages == 2
    assert plan2.expected_parent_nodes.get("memcpy", 0) == 0
    assert plan2.expected_parent_nodes["conditional"] == 4
    assert plan2.expected_parent_nodes["child_graph"] == 2


def _make_tiny_cfg(
    num_stages: int,
    *,
    kv_mode: str = "shared_terminal",
    halt_mode: str = "none",
    r_max: int = 3,
    use_input_injection: bool = True,
) -> d2.Decode2DConfig:
    if num_stages == 1:
        st0 = d2.Mamba2StageConfig(
            stage_idx=0, d_model=16, d_next=32, num_encoder_layers=1, num_decoder_layers=1, headdim=16, d_state=8, max_chunks=32
        )
        stages: tuple[d2.Mamba2StageConfig, ...] = (st0,)
        d_main = 32
    else:
        st0 = d2.Mamba2StageConfig(
            stage_idx=0, d_model=16, d_next=24, num_encoder_layers=1, num_decoder_layers=1, headdim=16, d_state=8, max_chunks=32
        )
        st1 = d2.Mamba2StageConfig(
            stage_idx=1, d_model=24, d_next=32, num_encoder_layers=1, num_decoder_layers=1, headdim=16, d_state=8, max_chunks=32
        )
        stages = (st0, st1)
        d_main = 32
    core = d2.LoopedCoreConfig(
        d_model=d_main,
        num_layers=4,
        num_heads=4,
        num_kv_heads=1,
        head_dim=8,
        intermediate_size=48,
        no_rope_layer_interval=4,
        r_max=r_max,
        use_input_injection=use_input_injection,
        kv_mode=kv_mode,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        halt_mode=halt_mode,
        convergence_tol=0.65,
        ouro_threshold=0.75,
        ouro_gate_bias_init=0.1,
    )
    return d2.Decode2DConfig(name=f"tiny_s{num_stages}_{kv_mode}_{halt_mode}", stages=stages, core=core, vocab_size=64, max_seq_len=32)


@pytest.mark.parametrize("num_stages", [1, 2])
@pytest.mark.parametrize("kv_mode", ["shared_terminal", "looped_mla"])
@pytest.mark.parametrize("halt_mode", ["none", "convergence", "ouro"])
def test_float64_exact_causality_1stage_and_2stage(num_stages: int, kv_mode: str, halt_mode: str) -> None:
    """Exact ``float64`` causality proof: mutating future bytes gives ``0.0`` diff on prefix."""
    cfg = _make_tiny_cfg(num_stages, kv_mode=kv_mode, halt_mode=halt_mode, r_max=3)
    params = d2.init_decode_2d_params_np(cfg, seed=104 + num_stages)
    byte_ids = np.array([10, 21, 32, 43, 54, 15, 26, 37, 48, 59, 12, 23], dtype=np.int32)
    res = d2.verify_decode_2d_causality_f64(cfg, params, byte_ids, cut_pos=6)
    assert res["strictly_causal"] is True
    assert res["max_prefix_diff"] == 0.0
    assert res["boundaries_match"] is True
    assert res["iters_match"] is True


@pytest.mark.parametrize("num_stages", [1, 2])
@pytest.mark.parametrize("kv_mode", ["shared_terminal", "looped_mla"])
def test_r1_matches_nonlooped_hnet_f64(num_stages: int, kv_mode: str) -> None:
    """``r_max = 1`` without Huginn injection matches standard non-looped H-Net step decode exactly."""
    cfg = _make_tiny_cfg(num_stages, kv_mode=kv_mode, halt_mode="none", r_max=1, use_input_injection=False)
    params = d2.init_decode_2d_params_np(cfg, seed=77 + num_stages)
    byte_ids = np.array([5, 19, 42, 7, 33, 58, 14, 27, 61, 9], dtype=np.int32)
    res = d2.verify_r1_matches_nonlooped_hnet_f64(cfg, params, byte_ids)
    assert res["exact_match"] is True
    assert res["max_diff"] == 0.0
    assert res["all_r1_iters"] is True


def test_kv_collapse_analytics_and_blackwell_l2_residency() -> None:
    """Verify exact 2-D KV-collapse ratios (324x / 576x) and Blackwell L2 residency table."""
    tbl = d2.kv_collapse_table_2d()
    assert len(tbl["rows"]) == 6
    assert tbl["shared_terminal_vs_byte_mha_x"] == pytest.approx(324.0, rel=1e-6)
    assert tbl["shared_terminal_vs_bpe_x"] == pytest.approx(20.25, rel=1e-6)
    assert tbl["looped_mla_vs_byte_mha_x"] == pytest.approx(576.0, rel=1e-6)
    assert tbl["looped_mla_vs_bpe_x"] == pytest.approx(36.0, rel=1e-6)

    l2_rows = d2.plan_decode2d_l2_residency_table()
    assert len(l2_rows) == 6
    by_key = {(r["preset"], r["kv_mode"]): r for r in l2_rows}
    # Smoke cores and 135M proxy core (~27 MiB) fit in RTX 5070 Ti (64 MiB), B200 (126 MiB), B300 (192 MiB)
    for key in (
        ("decode2d_1stage_gpu", "shared_terminal"),
        ("decode2d_2stage_gpu", "shared_terminal"),
        ("decode2d_proxy_135m", "shared_terminal"),
    ):
        row = by_key[key]
        assert row["per_device"]["rtx5070ti"]["l2_capacity_mib"] == 64
        assert row["per_device"]["b200"]["l2_capacity_mib"] == 126
        assert row["per_device"]["b300"]["l2_capacity_mib"] == 192
        assert row["per_device"]["rtx5070ti"]["fits_entire_core_in_l2"] is True
        assert row["per_device"]["b200"]["fits_entire_core_in_l2"] is True
        assert row["per_device"]["b300"]["fits_entire_core_in_l2"] is True


# ---------------------------------------------------------------------------
# Live Blackwell GPU Tests (-m gpu, gated via gpu_gate.py)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("num_stages", [1, 2])
def test_gpu_zero_bit_parity_oracle_dynamic_rmax_and_l2_pin(num_stages: int) -> None:
    """Live RTX 5070 Ti verification: 0-bit eager==async, oracle parity, dynamic r_max, L2 pin, 0-iter skips."""
    cfg = (
        d2.decode2d_1stage_gpu(r_max=4, max_seq_len=64, kv_mode="shared_terminal", halt_mode="none")
        if num_stages == 1
        else d2.decode2d_2stage_gpu(r_max=4, max_seq_len=64, kv_mode="shared_terminal", halt_mode="none")
    )
    params_np = d2.init_decode_2d_params_np(cfg, seed=2026 + num_stages * 100)
    byte_ids = np.random.default_rng(2043).integers(32, 127, size=(32,), dtype=np.int32)

    dec = d2.Decode2DGpu(cfg, params_np)
    plan = dec.build_async_graph()
    try:
        assert plan.max_conditional_depth == 1
        assert dec.parent_node_summary().get("memcpy", 0) == 0

        # 1. Fixed r_max=4: 0-bit parity between StagedConditionalGraphRunner (L2 pin ON) and eager host-sync
        out_async_pin = dec.run_async_sequence(byte_ids, l2_pin=True)
        out_async_nopin = dec.run_async_sequence(byte_ids, l2_pin=False)
        out_eager = dec.run_eager_sequence(byte_ids, l2_pin=True)

        assert float(np.max(np.abs(out_async_pin["logits"] - out_eager["logits"]))) == 0.0
        assert out_async_pin["logits_sha256"] == out_eager["logits_sha256"]
        assert out_async_pin["trace_sha256"] == out_eager["trace_sha256"]
        # L2 pin ON vs OFF must be 0-bit identical!
        assert out_async_pin["logits_sha256"] == out_async_nopin["logits_sha256"]

        # 2. Verify b_main == 0 executes 0 WHILE iterations and b_main == 1 executes r_max=4 iterations
        b_main = out_async_pin["b0"] if num_stages == 1 else (out_async_pin["b0"] & out_async_pin["b1"])
        assert int(np.sum(b_main == 0)) > 0, "Expected skipped bytes (b_main == 0)"
        assert int(np.sum(b_main == 1)) > 0, "Expected emitted chunks (b_main == 1)"
        assert bool(np.all(out_async_pin["iters"][b_main == 0] == 0))
        assert bool(np.all(out_async_pin["iters"][b_main == 1] == 4))
        assert int(out_async_pin["main_pos"]) == int(np.sum(b_main == 1))

        # 3. Compare GPU against CPU float64 oracle AND BF16-rounded oracle
        ref_logits, ref_infos, _ = d2.decode_2d_sequence_ref_f64(cfg, params_np, byte_ids, bf16_round=False)
        ref_b0 = np.array([inf["boundaries"][0] for inf in ref_infos], dtype=np.int32)
        assert np.array_equal(out_async_pin["b0"], ref_b0)
        if num_stages == 2:
            ref_b1 = np.array([inf["boundaries"][1] for inf in ref_infos], dtype=np.int32)
            assert np.array_equal(out_async_pin["b1"], ref_b1)
        rel_l2_f64 = float(
            np.linalg.norm(out_async_pin["logits"] - ref_logits) / max(float(np.linalg.norm(ref_logits)), 1e-12)
        )
        max_rel_f64 = float(np.max(np.abs(out_async_pin["logits"] - ref_logits))) / max(
            float(np.max(np.abs(ref_logits))), 1e-12
        )
        assert rel_l2_f64 < 2e-2, f"GPU vs f64 oracle rel_l2 too high: {rel_l2_f64}"
        assert max_rel_f64 < 1e-2, f"GPU vs f64 oracle max_abs/max_ref too high: {max_rel_f64}"

        ref_bf16, _, _ = d2.decode_2d_sequence_ref_f64(cfg, params_np, byte_ids, bf16_round=True)
        rel_l2_bf16 = float(
            np.linalg.norm(out_async_pin["logits"] - ref_bf16) / max(float(np.linalg.norm(ref_bf16)), 1e-12)
        )
        max_abs_bf16 = float(np.max(np.abs(out_async_pin["logits"] - ref_bf16)))
        assert rel_l2_bf16 < 5e-3, f"GPU vs bf16-rounded oracle rel_l2 too high: {rel_l2_bf16}"
        assert max_abs_bf16 < 5e-2, f"GPU vs bf16-rounded oracle max_abs too high: {max_abs_bf16}"

        # 4. Dynamic set_while_max_iters WITHOUT rebuilding the CUDA graph!
        for dyn_r in (2, 6):
            dec.set_while_max_iters(dyn_r)
            dyn_async = dec.run_async_sequence(byte_ids, l2_pin=True)
            dyn_eager = dec.run_eager_sequence(byte_ids, l2_pin=True)
            assert dyn_async["logits_sha256"] == dyn_eager["logits_sha256"]
            assert dyn_async["trace_sha256"] == dyn_eager["trace_sha256"]
            b_m = dyn_async["b0"] if num_stages == 1 else (dyn_async["b0"] & dyn_async["b1"])
            assert bool(np.all(dyn_async["iters"][b_m == 0] == 0))
            assert bool(np.all(dyn_async["iters"][b_m == 1] == dyn_r))
    finally:
        dec.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("num_stages", "kv_mode", "halt_mode"),
    [
        (1, "shared_terminal", "ouro"),
        (1, "shared_terminal", "convergence"),
        (2, "shared_terminal", "ouro"),
        (1, "looped_mla", "none"),
        (2, "looped_mla", "ouro"),
    ],
)
def test_gpu_early_exit_and_looped_mla_zero_bit_parity(num_stages: int, kv_mode: str, halt_mode: str) -> None:
    """Verify 0-bit parity, adaptive early-exit halting, and ``looped_mla`` oracle accuracy on GPU."""
    base_fn = d2.decode2d_1stage_gpu if num_stages == 1 else d2.decode2d_2stage_gpu
    cfg = base_fn(
        r_max=4,
        max_seq_len=64,
        kv_mode=kv_mode,
        halt_mode=halt_mode,
        convergence_tol=0.65,
        ouro_threshold=0.75,
    )
    params_np = d2.init_decode_2d_params_np(cfg, seed=3100 + num_stages * 10)
    byte_ids = np.random.default_rng(2099).integers(32, 127, size=(32,), dtype=np.int32)

    dec = d2.Decode2DGpu(cfg, params_np)
    plan = dec.build_async_graph()
    try:
        assert plan.max_conditional_depth == 1
        out_async = dec.run_async_sequence(byte_ids, l2_pin=True)
        out_eager = dec.run_eager_sequence(byte_ids, l2_pin=True)

        assert float(np.max(np.abs(out_async["logits"] - out_eager["logits"]))) == 0.0
        assert out_async["logits_sha256"] == out_eager["logits_sha256"]
        assert out_async["trace_sha256"] == out_eager["trace_sha256"]

        b_main = out_async["b0"] if num_stages == 1 else (out_async["b0"] & out_async["b1"])
        assert bool(np.all(out_async["iters"][b_main == 0] == 0))
        chunk_iters = out_async["chunk_depths"]
        assert len(chunk_iters) == int(np.sum(b_main == 1))
        assert bool(np.all((chunk_iters >= 1) & (chunk_iters <= 4)))
        if halt_mode != "none":
            # Early exit must actually halt before r_max on at least one chunk
            assert float(np.mean(chunk_iters)) < 4.0, f"Expected early exit in {halt_mode}, got {chunk_iters.tolist()}"

        if kv_mode == "looped_mla" and halt_mode == "none":
            ref_logits, _ref_infos, _ = d2.decode_2d_sequence_ref_f64(cfg, params_np, byte_ids, bf16_round=False)
            rel_l2 = float(
                np.linalg.norm(out_async["logits"] - ref_logits) / max(float(np.linalg.norm(ref_logits)), 1e-12)
            )
            assert rel_l2 < 5e-2, f"looped_mla GPU vs f64 oracle rel_l2={rel_l2}"
    finally:
        dec.close()


@pytest.mark.gpu
def test_gpu_benchmark_entry_point_and_speedup_report() -> None:
    """Exercise shared ``run_decode_2d_benchmark`` entry point on RTX 5070 Ti and verify JSON output."""
    report = d2.run_decode_2d_benchmark(
        target_name="rtx5070ti",
        stages=(1, 2),
        r_values=(1, 2, 4, 7),
        seq_len=32,
        l2_pin=True,
        kv_mode="shared_terminal",
        halt_modes=("none", "ouro"),
        warmup=1,
        repeats=3,
        seed=2026,
    )
    # Must be strictly JSON-serializable
    encoded = json.dumps(report)
    assert len(encoded) > 500
    assert report["all_zero_bit_parity"] is True
    assert report["max_conditional_depth"] == 1
    assert len(report["runs"]) == 12  # (4 fixed + 1 l2off + 1 ouro) x 2 stages

    print("\n=== RTX 5070 Ti 2-D Adaptive Byte Decode Benchmark (seq_len=32) ===")
    for r in report["runs"]:
        assert r["eager_vs_async_max_diff"] == 0.0
        assert r["parent_node_summary"].get("memcpy", 0) == 0
        print(
            f"  {r['label']:26s} | async={r['us_per_byte']:7.1f} us/B ({r['bytes_per_sec']:7.0f} B/s) | "
            f"eager={r['eager_us_per_byte']:7.1f} us/B | speedup={r['speedup_vs_eager']:5.2f}x | "
            f"chunks={r['chunks_emitted']:2d} | iters/ch={r['iters_per_chunk']:.2f} | "
            f"sha256={r['logits_sha256_async'][:12]}"
        )
    print(f"  summary_sha256={report['summary_sha256']}")
