# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU smoke & GPU integration verification tests for Round 108 ``zipsr-looped-hnet``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_study as rs
import sleek


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except (OSError, RuntimeError, sleek.CudaError):
        return False


def test_cpu_smoke_all_round108_experiments(tmp_path: Path) -> None:
    """Full CPU smoke across prof, a, b, c with zero PyTorch in core."""
    out_dir = tmp_path / "r108_out"
    rc = rs.main(["--exp", "all", "--cpu-smoke", "--out-dir", str(out_dir)])
    assert rc == 0
    for key, fname in rs.RECEIPT_FILES.items():
        p = out_dir / fname
        assert p.is_file(), f"Missing receipt for {key}: {p}"
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert doc["schema_version"] == 1

    exp_a = json.loads((out_dir / rs.RECEIPT_FILES["a"]).read_text(encoding="utf-8"))
    assert len(exp_a["runs"]) == 3
    for rec in exp_a["runs"].values():
        assert rec["nan_count"] == 0
        assert rec["router_flip_summary"] is not None

    exp_b = json.loads((out_dir / rs.RECEIPT_FILES["b"]).read_text(encoding="utf-8"))
    assert len(exp_b["runs"]) == 3
    for rec in exp_b["runs"].values():
        assert rec["nan_count"] == 0

    exp_c = json.loads((out_dir / rs.RECEIPT_FILES["c"]).read_text(encoding="utf-8"))
    assert len(exp_c["vram_3b_matrix"]) == 8
    arch = exp_c["official_archprofile_check"]
    if arch.get("available"):
        assert arch["router_fp32_protected"] is True
        assert arch["core_4bit_cautious"] is True


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_zipsr_v4_ext_inside_looped_hnet_cudagraph() -> None:
    """Verify ZipSR v4_ext (SR, Cautious, Kahan) captures cleanly inside LoopedHNetSmol CUDAGraph."""
    cfg = rs.build_model_config("looped_hnet1_smol_v2", scale="rtx_20m", total_steps=10, cpu_smoke=False)
    model = rs.LoopedHNetSmolModel(cfg)
    bundle = rs._load_corpora_and_eval(corpora_dir=rs.DEFAULT_CORPORA_DIR, cpu_smoke=False, scale="rtx_20m")
    sampler = rs._dp.PackedBatchSampler(
        bundle.get_split("mixed", "train"), batch_size=cfg.batch_size, seq_len=cfg.seq_len, bpe=None, seed=9
    )
    b_np = model.prepare_batch_numpy(sampler.next_batch(), use_embedding_segments=True)

    for arm in ("zipsr_fp32_router", "zipsr_cautious_router_exempt", "zipsr_bf16_int8_kahan"):
        tr = rs.make_trainer_for_arm(model, arm, device="cuda", seed=0)
        l1 = float(tr.step(b_np))
        l2 = float(tr.step(b_np))
        assert l1 > 0.0 and l2 > 0.0
        assert isinstance(tr.optimizer, rs.ZipSRAdamW)
        assert len(tr.optimizer._bound_updates) == 2  # 1 ZipSR MT + 1 FP32-master MT!
        rs._cleanup_gpu("cuda", tr)
