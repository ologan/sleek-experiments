# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Permanent Unbreakable Autoregressive Causality Gate, Masked Router Health & R109 300MB Checks.

100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``), zero private ``sleek._*`` imports.

Covers:
  1. Strict bit-exact (``max|diff| == 0.0``) autoregressive causality across ALL 6 variants
     (``bpe_smol``, ``looped_bpe_smol``, ``hnet1_smol``, ``hnet2_smol``, ``looped_hnet1_smol``,
     ``looped_hnet2_smol``) and ALL causal depth modes (``fixed``, ``fixed_prior``, ``ouro``)
     on BOTH CPU ``forward_ref_f64`` AND GPU BF16 ``ForwardEvalRunner``:
       - Single-document suffix perturbation at ``t_cut = L // 2``
       - Single-document single-byte/token perturbation at ``t_cut``
       - Packed multi-document isolation (``Doc 1 -> Doc 0`` strictly ``0.0`` everywhere;
         ``Doc 0 -> Doc 1`` strictly ``0.0`` on BPE, and ``xfail(strict=True)`` on H-Net until
         ``mamba2_ssd_chunk_scan`` adds ``doc_id`` state reset)
  2. Explicit regression proof that legacy ``entropy_coupled`` and ``entropy_coupled_v2`` FAIL
     causality on hierarchical H-Net (CPU & GPU) due to future ``chunk_ends`` lookahead and
     sequence-wide z-score normalization (``entropy_coupled_v2`` also breaks ``Doc 1 -> Doc 0``).
  3. Exact all-batch masked ``RouterHealthAccumulator``, ``router_health_report(..., doc_id=...)``,
     and ``sample_std`` (``ddof=1``) verification eliminating the B200 88%-padded tail-batch bug.
  4. R109 300 MB corpus, ``V = 16,384`` BPE tokenizer, and full-split ``max_eval_bytes=None`` checks.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_local(name: str) -> Any:
    ns_key = f"looped_hnet_smol.{name}"
    if ns_key in sys.modules:
        return sys.modules[ns_key]
    path = ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(ns_key, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_local("config")
_mdl = _load_local("model")
_diag = _load_local("diagnostics")
_dp = _load_local("data_pipeline")
_run = _load_local("run_experiments")

CAUSAL_VARIANT_DEPTH_CASES: list[tuple[str, str]] = [
    ("bpe_smol", "fixed"),
    ("looped_bpe_smol", "fixed"),
    ("looped_bpe_smol", "fixed_prior"),
    ("looped_bpe_smol", "ouro"),
    ("looped_bpe_smol", "random_depth"),
    ("looped_bpe_smol", "ouro_deep_sup"),
    ("looped_bpe_smol", "causal_pchunk_depth"),
    ("hnet1_smol", "fixed"),
    ("hnet2_smol", "fixed"),
    ("looped_hnet1_smol", "fixed"),
    ("looped_hnet1_smol", "fixed_prior"),
    ("looped_hnet1_smol", "ouro"),
    ("looped_hnet1_smol", "random_depth"),
    ("looped_hnet1_smol", "ouro_deep_sup"),
    ("looped_hnet1_smol", "causal_pchunk_depth"),
    ("looped_hnet2_smol", "fixed"),
    ("looped_hnet2_smol", "fixed_prior"),
    ("looped_hnet2_smol", "ouro"),
    ("looped_hnet2_smol", "random_depth"),
    ("looped_hnet2_smol", "ouro_deep_sup"),
    ("looped_hnet2_smol", "causal_pchunk_depth"),
]

NONCAUSAL_LEGACY_CASES: list[tuple[str, str]] = [
    ("looped_hnet1_smol", "entropy_coupled"),
    ("looped_hnet1_smol", "entropy_coupled_v2"),
    ("looped_hnet2_smol", "entropy_coupled"),
    ("looped_hnet2_smol", "entropy_coupled_v2"),
]

BPE_DOC0_TO_DOC1_CASES: list[tuple[str, str]] = [
    ("bpe_smol", "fixed"),
    ("looped_bpe_smol", "fixed"),
    ("looped_bpe_smol", "fixed_prior"),
    ("looped_bpe_smol", "ouro"),
    ("looped_bpe_smol", "random_depth"),
    ("looped_bpe_smol", "ouro_deep_sup"),
    ("looped_bpe_smol", "causal_pchunk_depth"),
]

HNET_DOC0_TO_DOC1_CASES: list[tuple[str, str]] = [
    ("hnet1_smol", "fixed"),
    ("hnet2_smol", "fixed"),
    ("looped_hnet1_smol", "fixed"),
    ("looped_hnet1_smol", "fixed_prior"),
    ("looped_hnet1_smol", "ouro"),
    ("looped_hnet1_smol", "random_depth"),
    ("looped_hnet1_smol", "ouro_deep_sup"),
    ("looped_hnet1_smol", "causal_pchunk_depth"),
    ("looped_hnet2_smol", "fixed"),
    ("looped_hnet2_smol", "fixed_prior"),
    ("looped_hnet2_smol", "ouro"),
    ("looped_hnet2_smol", "random_depth"),
    ("looped_hnet2_smol", "ouro_deep_sup"),
    ("looped_hnet2_smol", "causal_pchunk_depth"),
]


def _make_cpu_model(
    variant: str,
    depth_mode: str,
    *,
    full_m_cap: bool = True,
    reset_ssd_on_doc: bool = False,
    split_dt_proj: bool = False,
    pos_mode: str | None = None,
    allow_noncausal_legacy: bool = False,
) -> Any:
    base = _cfg.get_preset(variant, "tiny_ci", budget="iso_flop")
    ov: dict[str, Any] = {
        "batch_size": 2,
        "dtype": "float32",
        "depth_mode": depth_mode,
        "allow_noncausal_legacy": bool(allow_noncausal_legacy),
        "reset_ssd_on_doc": bool(reset_ssd_on_doc),
        "split_dt_proj": bool(split_dt_proj),
        "z_loss_coeff": 0.0,
    }
    if pos_mode is not None:
        ov["pos_mode"] = pos_mode
    if "looped" in variant:
        ov["loop_depth"] = 3
    if full_m_cap and base.stages:
        ov["stages"] = tuple(replace(st, max_chunks=base.seq_len) for st in base.stages)
    return _mdl.LoopedHNetSmolModel(base.with_overrides(**ov))


def _make_gpu_model(
    variant: str,
    depth_mode: str,
    *,
    full_m_cap: bool = True,
    reset_ssd_on_doc: bool = False,
    split_dt_proj: bool = False,
    allow_noncausal_legacy: bool = False,
) -> Any:
    base = _cfg.get_preset(variant, "rtx_20m", budget="iso_flop")
    seq_len = 128
    ov: dict[str, Any] = {
        "batch_size": 2,
        "seq_len": seq_len,
        "num_core_layers": 2,
        "num_prelude_layers": 0,
        "num_coda_layers": 0,
        "dtype": "bfloat16",
        "depth_mode": depth_mode,
        "allow_noncausal_legacy": bool(allow_noncausal_legacy),
        "reset_ssd_on_doc": bool(reset_ssd_on_doc),
        "split_dt_proj": bool(split_dt_proj),
        "z_loss_coeff": 0.0,
    }
    if "looped" in variant:
        ov["loop_depth"] = 3
    if base.stages:
        ov["stages"] = tuple(
            replace(
                st,
                max_chunks=(seq_len if full_m_cap else min(seq_len, max(32, st.max_chunks))),
                num_encoder_layers=1,
                num_decoder_layers=1,
            )
            for st in base.stages
        )
    return _mdl.LoopedHNetSmolModel(base.with_overrides(**ov))


def _project_logits_from_h_final(
    model: Any,
    params: dict[str, np.ndarray],
    h_final: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    c = model.cfg
    l_dim = int(c.seq_len)
    if c.is_hierarchical:
        lm_w = params["byte_embed"] if c.tie_word_embeddings else params["lm_head"]
    else:
        lm_w = params["embed_weight"] if c.tie_word_embeddings else params["lm_head_weight"]
    h64 = np.asarray(h_final, dtype=np.float64).reshape(batch_size * l_dim, -1)
    logits = h64 @ np.asarray(lm_w, dtype=np.float64).T
    return logits.reshape(batch_size, l_dim, int(c.vocab_size))


# ===========================================================================
# 0. Hard Invariants: Zero PyTorch & Zero Private sleek._* Imports
# ===========================================================================


def test_zero_torch_and_zero_private_sleek_imports_owned_files() -> None:
    assert "torch" not in sys.modules
    owned = (
        ROOT / "config.py",
        ROOT / "model.py",
        ROOT / "decode_2d.py",
        ROOT.parent / "hnet-repro" / "mamba2_block.py",
        ROOT / "diagnostics.py",
        ROOT / "prepare_corpora.py",
        ROOT / "data_pipeline.py",
        Path(__file__).resolve(),
    )
    for path in owned:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), path
                    assert not alias.name.startswith("sleek._"), path
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), path
                assert not mod.startswith("sleek._"), path
                if mod == "sleek":
                    for alias in node.names:
                        assert not alias.name.startswith("_"), path


# ===========================================================================
# 1. CPU forward_ref_f64 Strict Autoregressive Causality Gate (Bit-Exact 0.0)
# ===========================================================================


@pytest.mark.parametrize(("variant", "depth_mode"), CAUSAL_VARIANT_DEPTH_CASES)
def test_cpu_f64_strict_causality_single_doc_and_doc1_to_doc0(
    variant: str,
    depth_mode: str,
) -> None:
    model = _make_cpu_model(variant, depth_mode)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    inp = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim), dtype=np.int32)
    doc_single = np.zeros((b_dim, l_dim), dtype=np.int32)

    # 1a. Single-doc suffix perturbation at t_cut = L // 2
    inp_suffix = inp.copy()
    inp_suffix[:, t_cut:] = (inp_suffix[:, t_cut:] + 7) % int(c.vocab_size)
    ref_base = model.forward_ref_f64(params, inp, doc_id=doc_single)
    ref_suffix = model.forward_ref_f64(params, inp_suffix, doc_id=doc_single)

    prefix_diff_suffix = float(
        np.max(np.abs(ref_base["logits"][:, :t_cut] - ref_suffix["logits"][:, :t_cut]))
    )
    suffix_diff_suffix = float(
        np.max(np.abs(ref_base["logits"][:, t_cut:] - ref_suffix["logits"][:, t_cut:]))
    )
    assert prefix_diff_suffix == 0.0, (
        f"CAUSALITY VIOLATION ({variant}/{depth_mode}, suffix@{t_cut}): max|diff|={prefix_diff_suffix}"
    )
    assert suffix_diff_suffix > 1e-3, "Perturbation must be non-trivial on t >= t_cut"

    # 1b. Single-doc single-byte/token perturbation at exact t_cut
    inp_single_tok = inp.copy()
    inp_single_tok[:, t_cut] = (inp_single_tok[:, t_cut] + 13) % int(c.vocab_size)
    ref_single_tok = model.forward_ref_f64(params, inp_single_tok, doc_id=doc_single)

    prefix_diff_tok = float(
        np.max(np.abs(ref_base["logits"][:, :t_cut] - ref_single_tok["logits"][:, :t_cut]))
    )
    suffix_diff_tok = float(
        np.max(np.abs(ref_base["logits"][:, t_cut:] - ref_single_tok["logits"][:, t_cut:]))
    )
    assert prefix_diff_tok == 0.0, (
        f"CAUSALITY VIOLATION ({variant}/{depth_mode}, single-byte@{t_cut}): max|diff|={prefix_diff_tok}"
    )
    assert suffix_diff_tok > 1e-3, "Single-byte perturbation must change logits at t >= t_cut"

    # 1c. Packed multi-document isolation: modifying Doc 1 must produce 0.0 change on Doc 0
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1
    pos_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    pos_packed[:, :t_cut] = np.arange(t_cut, dtype=np.int32)
    pos_packed[:, t_cut:] = np.arange(l_dim - t_cut, dtype=np.int32)

    inp_m1 = inp.copy()
    inp_m1[:, t_cut:] = (inp_m1[:, t_cut:] + 19) % int(c.vocab_size)

    ref_p_base = model.forward_ref_f64(params, inp, doc_id=doc_packed, pos_ids=pos_packed)
    ref_p_m1 = model.forward_ref_f64(params, inp_m1, doc_id=doc_packed, pos_ids=pos_packed)

    doc0_diff = float(
        np.max(np.abs(ref_p_base["logits"][:, :t_cut] - ref_p_m1["logits"][:, :t_cut]))
    )
    doc1_diff = float(
        np.max(np.abs(ref_p_base["logits"][:, t_cut:] - ref_p_m1["logits"][:, t_cut:]))
    )
    assert doc0_diff == 0.0, (
        f"PACKED DOC1->DOC0 VIOLATION ({variant}/{depth_mode}): max|diff|={doc0_diff}"
    )
    assert doc1_diff > 1e-3


@pytest.mark.parametrize(("variant", "depth_mode"), BPE_DOC0_TO_DOC1_CASES)
def test_cpu_f64_packed_doc0_to_doc1_isolation_bpe(variant: str, depth_mode: str) -> None:
    model = _make_cpu_model(variant, depth_mode)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    inp = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1
    pos_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    pos_packed[:, :t_cut] = np.arange(t_cut, dtype=np.int32)
    pos_packed[:, t_cut:] = np.arange(l_dim - t_cut, dtype=np.int32)

    inp_m0 = inp.copy()
    inp_m0[:, :t_cut] = (inp_m0[:, :t_cut] + 23) % int(c.vocab_size)

    ref_base = model.forward_ref_f64(params, inp, doc_id=doc_packed, pos_ids=pos_packed)
    ref_m0 = model.forward_ref_f64(params, inp_m0, doc_id=doc_packed, pos_ids=pos_packed)

    doc1_diff = float(np.max(np.abs(ref_base["logits"][:, t_cut:] - ref_m0["logits"][:, t_cut:])))
    doc0_diff = float(np.max(np.abs(ref_base["logits"][:, :t_cut] - ref_m0["logits"][:, :t_cut])))
    assert doc1_diff == 0.0, f"PACKED DOC0->DOC1 LEAK ({variant}/{depth_mode}): {doc1_diff}"
    assert doc0_diff > 1e-3


@pytest.mark.xfail(
    strict=True,
    reason="mamba2_ssd_chunk_scan lacks doc_id state reset (forward-only; strictly causal in time)",
)
@pytest.mark.parametrize(("variant", "depth_mode"), HNET_DOC0_TO_DOC1_CASES)
def test_cpu_f64_packed_doc0_to_doc1_isolation_hnet(variant: str, depth_mode: str) -> None:
    model = _make_cpu_model(variant, depth_mode, full_m_cap=True)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    inp = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1

    inp_m0 = inp.copy()
    inp_m0[:, :t_cut] = (inp_m0[:, :t_cut] + 23) % int(c.vocab_size)

    ref_base = model.forward_ref_f64(params, inp, doc_id=doc_packed)
    ref_m0 = model.forward_ref_f64(params, inp_m0, doc_id=doc_packed)

    doc1_diff = float(np.max(np.abs(ref_base["logits"][:, t_cut:] - ref_m0["logits"][:, t_cut:])))
    assert doc1_diff == 0.0


@pytest.mark.parametrize(("variant", "depth_mode"), HNET_DOC0_TO_DOC1_CASES)
def test_cpu_f64_packed_doc0_to_doc1_isolation_hnet_reset_ssd_on_doc(
    variant: str,
    depth_mode: str,
) -> None:
    """With ``reset_ssd_on_doc=True``, packed ``Doc 0 -> Doc 1`` leakage is eliminated cleanly."""
    model = _make_cpu_model(
        variant,
        depth_mode,
        full_m_cap=True,
        reset_ssd_on_doc=True,
        split_dt_proj=True,
        pos_mode="byte_offset_3_1",
    )
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    inp = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1

    inp_m0 = inp.copy()
    inp_m0[:, :t_cut] = (inp_m0[:, :t_cut] + 23) % int(c.vocab_size)

    ref_base = model.forward_ref_f64(params, inp, doc_id=doc_packed)
    ref_m0 = model.forward_ref_f64(params, inp_m0, doc_id=doc_packed)

    doc1_diff = float(np.max(np.abs(ref_base["logits"][:, t_cut:] - ref_m0["logits"][:, t_cut:])))
    doc0_diff = float(np.max(np.abs(ref_base["logits"][:, :t_cut] - ref_m0["logits"][:, :t_cut])))
    assert doc1_diff < 1e-12, f"DOC0->DOC1 LEAK WITH reset_ssd_on_doc=True ({variant}/{depth_mode}): {doc1_diff}"
    assert doc0_diff > 1e-3


@pytest.mark.parametrize(("variant", "depth_mode"), NONCAUSAL_LEGACY_CASES)
def test_cpu_f64_legacy_entropy_coupled_fails_causality_regression(
    variant: str,
    depth_mode: str,
) -> None:
    """Explicit regression documentation proving legacy entropy_coupled(_v2) leaks future bytes."""
    model = _make_cpu_model(variant, depth_mode, full_m_cap=True, allow_noncausal_legacy=True)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    inp = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim), dtype=np.int32)
    doc_single = np.zeros((b_dim, l_dim), dtype=np.int32)

    # Single-byte perturbation at t_cut alters future chunk_ends[j] -> leaks into t < t_cut!
    inp_sb = inp.copy()
    inp_sb[:, t_cut] = (inp_sb[:, t_cut] + 13) % int(c.vocab_size)
    ref_base = model.forward_ref_f64(params, inp, doc_id=doc_single)
    ref_sb = model.forward_ref_f64(params, inp_sb, doc_id=doc_single)
    leak_single = float(np.max(np.abs(ref_base["logits"][:, :t_cut] - ref_sb["logits"][:, :t_cut])))
    assert leak_single > 1e-4, (
        f"Expected legacy {variant}/{depth_mode} to leak future bytes via chunk_ends, got {leak_single}"
    )

    # entropy_coupled_v2 additionally leaks across packed documents (Doc 1 -> Doc 0) via row z-score!
    if depth_mode == "entropy_coupled_v2":
        doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
        doc_packed[:, t_cut:] = 1
        inp_m1 = inp.copy()
        inp_m1[:, t_cut:] = (inp_m1[:, t_cut:] + 19) % int(c.vocab_size)
        ref_p0 = model.forward_ref_f64(params, inp, doc_id=doc_packed)
        ref_p1 = model.forward_ref_f64(params, inp_m1, doc_id=doc_packed)
        leak_doc0 = float(np.max(np.abs(ref_p0["logits"][:, :t_cut] - ref_p1["logits"][:, :t_cut])))
        assert leak_doc0 > 1e-5, (
            f"Expected legacy {variant}/entropy_coupled_v2 to leak Doc 1 -> Doc 0 via row z-score, "
            f"got {leak_doc0}"
        )


# ===========================================================================
# 2. GPU ForwardEvalRunner Strict Autoregressive Causality Gate (Bit-Exact 0.0)
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.parametrize(("variant", "depth_mode"), CAUSAL_VARIANT_DEPTH_CASES)
def test_gpu_forward_eval_runner_strict_causality_single_doc_and_doc1_to_doc0(
    variant: str,
    depth_mode: str,
) -> None:
    import sleek

    model = _make_gpu_model(variant, depth_mode, full_m_cap=True)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    seqs = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim + 1), dtype=np.int32)
    doc_single = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1

    seqs_suffix = seqs.copy()
    seqs_suffix[:, t_cut:] = (seqs_suffix[:, t_cut:] + 7) % int(c.vocab_size)

    seqs_sb = seqs.copy()
    seqs_sb[:, t_cut] = (seqs_sb[:, t_cut] + 13) % int(c.vocab_size)

    seqs_m1 = seqs.copy()
    seqs_m1[:, t_cut:] = (seqs_m1[:, t_cut:] + 19) % int(c.vocab_size)

    b_base = model.prepare_batch_numpy(seqs, doc_id=doc_single, use_embedding_segments=True)
    b_suffix = model.prepare_batch_numpy(seqs_suffix, doc_id=doc_single, use_embedding_segments=True)
    b_sb = model.prepare_batch_numpy(seqs_sb, doc_id=doc_single, use_embedding_segments=True)
    b_p_base = model.prepare_batch_numpy(seqs, doc_id=doc_packed, use_embedding_segments=True)
    b_p_m1 = model.prepare_batch_numpy(seqs_m1, doc_id=doc_packed, use_embedding_segments=True)

    runner = _run.ForwardEvalRunner(
        model, params, batch_size=b_dim, device="cuda", dtype="bfloat16", return_h_final=True
    )
    try:
        _, aux_base = runner.eval_step(b_base)
        _, aux_suffix = runner.eval_step(b_suffix)
        _, aux_sb = runner.eval_step(b_sb)
        _, aux_p_base = runner.eval_step(b_p_base)
        _, aux_p_m1 = runner.eval_step(b_p_m1)

        h_base = aux_base["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_suffix = aux_suffix["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_sb = aux_sb["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_p_base = aux_p_base["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_p_m1 = aux_p_m1["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)

        assert float(np.max(np.abs(h_base[:, :t_cut] - h_suffix[:, :t_cut]))) == 0.0
        assert float(np.max(np.abs(h_base[:, t_cut:] - h_suffix[:, t_cut:]))) > 1e-3

        assert float(np.max(np.abs(h_base[:, :t_cut] - h_sb[:, :t_cut]))) == 0.0
        assert float(np.max(np.abs(h_base[:, t_cut:] - h_sb[:, t_cut:]))) > 1e-3

        assert float(np.max(np.abs(h_p_base[:, :t_cut] - h_p_m1[:, :t_cut]))) == 0.0
        assert float(np.max(np.abs(h_p_base[:, t_cut:] - h_p_m1[:, t_cut:]))) > 1e-3

        # Also verify projected logits bit-exact 0.0
        l_base = _project_logits_from_h_final(model, params, aux_base["h_final"], b_dim)
        l_suffix = _project_logits_from_h_final(model, params, aux_suffix["h_final"], b_dim)
        assert float(np.max(np.abs(l_base[:, :t_cut] - l_suffix[:, :t_cut]))) == 0.0
    finally:
        runner.close()
        sleek.cuda.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize(("variant", "depth_mode"), BPE_DOC0_TO_DOC1_CASES)
def test_gpu_forward_eval_runner_packed_doc0_to_doc1_isolation_bpe(
    variant: str,
    depth_mode: str,
) -> None:
    import sleek

    model = _make_gpu_model(variant, depth_mode)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    seqs = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim + 1), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1
    seqs_m0 = seqs.copy()
    seqs_m0[:, :t_cut] = (seqs_m0[:, :t_cut] + 23) % int(c.vocab_size)

    b_base = model.prepare_batch_numpy(seqs, doc_id=doc_packed, use_embedding_segments=True)
    b_m0 = model.prepare_batch_numpy(seqs_m0, doc_id=doc_packed, use_embedding_segments=True)

    runner = _run.ForwardEvalRunner(
        model, params, batch_size=b_dim, device="cuda", dtype="bfloat16", return_h_final=True
    )
    try:
        _, aux_base = runner.eval_step(b_base)
        _, aux_m0 = runner.eval_step(b_m0)
        h_base = aux_base["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_m0 = aux_m0["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        assert float(np.max(np.abs(h_base[:, t_cut:] - h_m0[:, t_cut:]))) == 0.0
        assert float(np.max(np.abs(h_base[:, :t_cut] - h_m0[:, :t_cut]))) > 1e-3
    finally:
        runner.close()
        sleek.cuda.synchronize()


@pytest.mark.gpu
@pytest.mark.xfail(
    strict=True,
    reason="mamba2_ssd_chunk_scan lacks doc_id state reset (forward-only; strictly causal in time)",
)
@pytest.mark.parametrize(("variant", "depth_mode"), HNET_DOC0_TO_DOC1_CASES)
def test_gpu_forward_eval_runner_packed_doc0_to_doc1_isolation_hnet(
    variant: str,
    depth_mode: str,
) -> None:
    import sleek

    model = _make_gpu_model(variant, depth_mode, full_m_cap=True)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    seqs = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim + 1), dtype=np.int32)
    doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
    doc_packed[:, t_cut:] = 1
    seqs_m0 = seqs.copy()
    seqs_m0[:, :t_cut] = (seqs_m0[:, :t_cut] + 23) % int(c.vocab_size)

    b_base = model.prepare_batch_numpy(seqs, doc_id=doc_packed, use_embedding_segments=True)
    b_m0 = model.prepare_batch_numpy(seqs_m0, doc_id=doc_packed, use_embedding_segments=True)

    runner = _run.ForwardEvalRunner(
        model, params, batch_size=b_dim, device="cuda", dtype="bfloat16", return_h_final=True
    )
    try:
        _, aux_base = runner.eval_step(b_base)
        _, aux_m0 = runner.eval_step(b_m0)
        h_base = aux_base["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_m0 = aux_m0["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        assert float(np.max(np.abs(h_base[:, t_cut:] - h_m0[:, t_cut:]))) == 0.0
    finally:
        runner.close()
        sleek.cuda.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize(("variant", "depth_mode"), NONCAUSAL_LEGACY_CASES)
def test_gpu_forward_eval_runner_legacy_entropy_coupled_fails_causality(
    variant: str,
    depth_mode: str,
) -> None:
    import sleek

    model = _make_gpu_model(variant, depth_mode, full_m_cap=True, allow_noncausal_legacy=True)
    params = model.init_params(seed=109)
    c = model.cfg
    b_dim, l_dim = 2, int(c.seq_len)
    t_cut = l_dim // 2

    rng = np.random.default_rng(7)
    seqs = rng.integers(0, int(c.vocab_size), size=(b_dim, l_dim + 1), dtype=np.int32)
    doc_single = np.zeros((b_dim, l_dim), dtype=np.int32)
    seqs_sb = seqs.copy()
    seqs_sb[:, t_cut] = (seqs_sb[:, t_cut] + 13) % int(c.vocab_size)

    b_base = model.prepare_batch_numpy(seqs, doc_id=doc_single, use_embedding_segments=True)
    b_sb = model.prepare_batch_numpy(seqs_sb, doc_id=doc_single, use_embedding_segments=True)

    runner = _run.ForwardEvalRunner(
        model, params, batch_size=b_dim, device="cuda", dtype="bfloat16", return_h_final=True
    )
    try:
        _, aux_base = runner.eval_step(b_base)
        _, aux_sb = runner.eval_step(b_sb)
        h_base = aux_base["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        h_sb = aux_sb["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
        leak = float(np.max(np.abs(h_base[:, :t_cut] - h_sb[:, :t_cut])))
        assert leak > 1e-3, f"Expected GPU {variant}/{depth_mode} to leak future bytes, got {leak}"

        if depth_mode == "entropy_coupled_v2":
            doc_packed = np.zeros((b_dim, l_dim), dtype=np.int32)
            doc_packed[:, t_cut:] = 1
            seqs_m1 = seqs.copy()
            seqs_m1[:, t_cut:] = (seqs_m1[:, t_cut:] + 19) % int(c.vocab_size)
            bp0 = model.prepare_batch_numpy(seqs, doc_id=doc_packed, use_embedding_segments=True)
            bp1 = model.prepare_batch_numpy(seqs_m1, doc_id=doc_packed, use_embedding_segments=True)
            _, ap0 = runner.eval_step(bp0)
            _, ap1 = runner.eval_step(bp1)
            hp0 = ap0["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
            hp1 = ap1["h_final"].reshape(b_dim, l_dim, -1).astype(np.float32)
            leak_d0 = float(np.max(np.abs(hp0[:, :t_cut] - hp1[:, :t_cut])))
            assert leak_d0 > 1e-3
    finally:
        runner.close()
        sleek.cuda.synchronize()


# ===========================================================================
# 3. Audit SEVERE-2 & MINOR-9: RouterHealthAccumulator & sample_std Proof
# ===========================================================================


def test_sample_std_unbiased_ddof1() -> None:
    assert _diag.sample_std([]) == 0.0
    assert _diag.sample_std([3.14]) == 0.0
    vals = [1.80, 1.82, 1.84]
    expected = float(np.std(vals, ddof=1))
    assert math.isclose(_diag.sample_std(vals), expected, rel_tol=0.0, abs_tol=1e-15)
    # Must strictly exceed population std (ddof=0) on finite n >= 2
    assert _diag.sample_std(vals) > float(np.std(vals, ddof=0))


def test_router_health_accumulator_eliminates_padded_tail_skew() -> None:
    """Reproduces the exact B200 88%-padded tail-batch bug and verifies exact global aggregation."""
    rng = np.random.default_rng(109)
    bs, seq_l, m_cap = 8, 64, 12

    acc = _diag.RouterHealthAccumulator(target_ratios=[6.0])
    all_valid_p: list[np.ndarray] = []
    all_valid_ep: list[np.ndarray] = []

    # 4 full batches: all 8 rows full (len=64), F=0.25 (16 boundaries/row > m_cap=12 -> 100% overflow!)
    for _ in range(4):
        doc_id = np.zeros((bs, seq_l), dtype=np.int32)
        b_mask = np.zeros((bs, seq_l), dtype=np.int32)
        b_mask[:, ::4] = 1  # 16 ones per row -> F = 0.25
        p_eff = rng.uniform(0.15, 0.85, size=(bs, seq_l)).astype(np.float64)
        cnts = np.full((bs,), m_cap, dtype=np.int32)
        raw_b_sum = np.full((bs,), 16.0, dtype=np.float64)
        chunk_starts = np.zeros((bs, m_cap), dtype=np.int32)
        chunk_doc_id = np.zeros((bs, m_cap), dtype=np.int32)
        ep = np.tile(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64), (bs, m_cap, 1))

        all_valid_p.append(p_eff.reshape(-1))
        all_valid_ep.append(ep.reshape(-1, 4))
        acc.update(
            {
                "s0_b_mask": b_mask,
                "s0_p_eff": p_eff,
                "s0_chunk_counts": cnts,
                "s0_chunk_starts": chunk_starts,
                "s0_chunk_doc_id": chunk_doc_id,
                "s0_raw_b_sum": raw_b_sum,
                "exit_probs": ep,
                "lm_loss": np.array([1.25], dtype=np.float64),
            },
            doc_id=doc_id,
        )

    # 1 severely padded tail batch (87.5% empty rows + 1 partial row of 16 bytes, no overflow!)
    tail_doc = np.full((bs, seq_l), -1, dtype=np.int32)
    tail_doc[0, :16] = 0
    tail_b = np.zeros((bs, seq_l), dtype=np.int32)
    tail_b[0, :16:4] = 1  # 4 boundaries in 16 valid bytes -> F = 0.25!
    tail_p = np.zeros((bs, seq_l), dtype=np.float64)
    tail_p[0, :16] = rng.uniform(0.15, 0.85, size=(16,))
    tail_cnts = np.zeros((bs,), dtype=np.int32)
    tail_cnts[0] = 4
    tail_raw_sum = np.zeros((bs,), dtype=np.float64)
    tail_raw_sum[0] = 4.0
    tail_starts = np.full((bs, m_cap), -1, dtype=np.int32)
    tail_starts[0, :4] = [0, 4, 8, 12]
    tail_cdoc = np.full((bs, m_cap), -1, dtype=np.int32)
    tail_cdoc[0, :4] = 0
    tail_ep = np.full((bs, m_cap, 4), 0.25, dtype=np.float64)
    tail_ep[0, :4] = np.array([0.05, 0.15, 0.30, 0.50], dtype=np.float64)

    all_valid_p.append(tail_p[0, :16])
    all_valid_ep.append(tail_ep[0, :4])
    tail_aux = {
        "s0_b_mask": tail_b,
        "s0_p_eff": tail_p,
        "s0_chunk_counts": tail_cnts,
        "s0_chunk_starts": tail_starts,
        "s0_chunk_doc_id": tail_cdoc,
        "s0_raw_b_sum": tail_raw_sum,
        "exit_probs": tail_ep,
        "lm_loss": np.array([1.50], dtype=np.float64),
    }

    # Verify old unmasked tail-only bug vs new masked tail report
    unmasked_tail = _diag.router_health_report(tail_aux, target_ratios=[6.0])
    assert unmasked_tail["stages"]["s0"]["boundary_rate_F"] < 0.01  # fake near-zero F without mask!

    masked_tail = _diag.router_health_report(tail_aux, target_ratios=[6.0], doc_id=tail_doc)
    ts0 = masked_tail["stages"]["s0"]
    assert math.isclose(ts0["boundary_rate_F"], 0.25, abs_tol=1e-12)
    assert math.isclose(ts0["empirical_compression"], 16.0 / 4.0, abs_tol=1e-12)
    assert ts0["n_nonempty_rows"] == 1
    assert ts0["n_full_rows"] == 0
    assert ts0["overflow_frac_nonempty"] == 0.0
    assert ts0["overflow_frac_full_rows"] is None  # no full rows -> honest None, never fake 0%

    # Now update accumulator with tail batch and verify exact global all-batch stats!
    acc.update(tail_aux, doc_id=tail_doc)
    rep = acc.finalize()
    s0 = rep["stages"]["s0"]

    expected_p = np.concatenate(all_valid_p)
    assert rep["num_batches"] == 5
    assert s0["n_valid_positions"] == 4 * bs * seq_l + 16
    assert s0["n_rows_total"] == 5 * bs
    assert s0["n_nonempty_rows"] == 33
    assert s0["n_full_rows"] == 32
    assert math.isclose(s0["boundary_rate_F"], 0.25, abs_tol=1e-12)
    assert math.isclose(s0["mean_p_eff"], float(np.mean(expected_p)), abs_tol=1e-12)
    assert math.isclose(s0["p_eff_std"], _diag.sample_std(expected_p), abs_tol=1e-12)
    assert math.isclose(s0["mean_chunk_count"], (32 * 12 + 4) / 33.0, abs_tol=1e-12)
    assert math.isclose(s0["mean_full_row_chunk_count"], 12.0, abs_tol=1e-12)
    assert math.isclose(s0["empirical_compression"], (32 * 64 + 16) / (32 * 12 + 4), abs_tol=1e-12)
    assert math.isclose(s0["overflow_frac_nonempty"], 32.0 / 33.0, abs_tol=1e-12)
    assert math.isclose(s0["overflow_frac"], 32.0 / 33.0, abs_tol=1e-12)
    assert math.isclose(s0["overflow_rate"], 32.0 / 33.0, abs_tol=1e-12)
    assert math.isclose(s0["overflow_frac_full_rows"], 1.0, abs_tol=1e-12)
    assert s0["max_raw_b_sum"] == 16.0
    assert s0["collapsed"] is False

    # Depth stats must strictly ignore padded chunk slots and match ddof=1 sample_std!
    ep_all = np.concatenate(all_valid_ep, axis=0)
    exp_d_all = ep_all @ np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    assert rep["depth"]["n_valid_items"] == ep_all.shape[0]
    assert math.isclose(rep["depth"]["mean_expected_depth"], float(np.mean(exp_d_all)), abs_tol=1e-12)
    assert math.isclose(rep["depth"]["depth_std"], _diag.sample_std(exp_d_all), abs_tol=1e-12)


# ===========================================================================
# 4. R109 300 MB Corpus, V=16,384 BPE & Default Full-Split max_eval_bytes
# ===========================================================================


def test_data_pipeline_default_max_eval_bytes_and_full_split() -> None:
    assert _dp.default_max_eval_bytes("enwik8") == 5_000_000
    assert _dp.default_max_eval_bytes("mixed") == 1_048_576
    assert _dp.default_max_eval_bytes("tiny_ci") is None

    tiny = _dp.load_corpus_split("tiny_ci", "val")
    bpe = _dp.ByteLevelBPE.train(bytes(tiny.data), vocab_size=320, min_freq=1)
    # Default max_eval_bytes=None must evaluate the entire split cleanly
    paired = _dp.build_corpus_eval_batches(
        tiny, bpe=bpe, batch_size=2, seq_len_byte=64, seq_len_bpe=64
    )
    assert paired["stats"]["total_span_bytes"] == tiny.num_bytes
    assert len(paired["byte_batches"]) >= 1
    assert len(paired["bpe_batches"]) >= 1


def test_r109_300m_corpus_and_bpe_v16384_materialized() -> None:
    cdir = _dp.DEFAULT_CORPORA_300M_DIR
    manifest_path = cdir / "manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["profile"] == "r109_300m"
    assert "source_provenance" in manifest
    assert "zero synthetic" not in json.dumps(manifest).lower()

    # Exact split sizes & domain balance
    m_tr = _dp.load_corpus_split("mixed", "train", corpora_dir=cdir)
    m_va = _dp.load_corpus_split("mixed", "val", corpora_dir=cdir)
    assert m_tr.num_bytes >= 300_000_000
    assert m_va.num_bytes >= 6_000_000
    assert manifest["corpora"]["mixed_train"]["train_val_hash_overlap"] == 0
    tr_shares = manifest["corpora"]["mixed_train"]["domain_shares"]
    va_shares = manifest["corpora"]["mixed_val"]["domain_shares"]
    assert 0.39 <= tr_shares["fineweb"] <= 0.41
    assert 0.39 <= tr_shares["code"] <= 0.41
    assert 0.19 <= tr_shares["enwik8"] <= 0.21
    assert 0.31 <= va_shares["fineweb"] <= 0.36
    assert 0.31 <= va_shares["code"] <= 0.36
    assert 0.31 <= va_shares["enwik8"] <= 0.36

    # Separate domain files & exact canonical enwik8 sizes
    fw_va = _dp.load_corpus_split("fineweb", "val", corpora_dir=cdir)
    co_va = _dp.load_corpus_split("code", "val", corpora_dir=cdir)
    e8_tr = _dp.load_corpus_split("enwik8", "train", corpora_dir=cdir)
    e8_va = _dp.load_corpus_split("enwik8", "val", corpora_dir=cdir)
    e8_te = _dp.load_corpus_split("enwik8", "test", corpora_dir=cdir)
    assert fw_va.num_bytes >= 2_000_000
    assert co_va.num_bytes >= 2_000_000
    assert e8_tr.num_bytes == 90_000_000
    assert e8_va.num_bytes == 5_000_000
    assert e8_te.num_bytes == 5_000_000

    # V = 16,384 BPE tokenizer + V = 8,192 / 4,096 compatibility
    bpe16 = _dp.load_bpe_tokenizer("v16384", corpora_dir=cdir)
    assert bpe16.vocab_size == 16384
    assert bpe16.vocab_size % 8 == 0
    probe = bytes(m_va.data[:65_536])
    toks = bpe16.encode(probe)
    assert bpe16.decode(toks) == probe
    assert bpe16.bytes_per_token(probe) > 3.2

    bpe8 = _dp.load_bpe_tokenizer("mixed_v8192", corpora_dir=cdir)
    bpe4 = _dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=cdir)
    assert bpe8.vocab_size == 8192
    assert bpe4.vocab_size == 4096
