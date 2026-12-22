# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Phase 1A verification tests for real multi-domain corpora, ByteLevelBPE,
packed multi-document batching, Cartesia Part 2 perturbations, and algorithmic tasks.

Runs 100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``) in stdlib + numpy + pytest only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import data_pipeline as dp
import eval_algorithmic as algo

CORPORA_DIR = dp.DEFAULT_CORPORA_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_packed_batch_invariants(
    batch: dp.PackedBatch,
    *,
    bpe: dp.ByteLevelBPE | None = None,
) -> None:
    b_sz, s_len = batch.input_ids.shape
    assert batch.targets.shape == (b_sz, s_len)
    assert batch.doc_id.shape == (b_sz, s_len)
    assert batch.pos_ids.shape == (b_sz, s_len)
    assert batch.input_ids.dtype == np.int32
    assert batch.targets.dtype == np.int32
    assert batch.doc_id.dtype == np.int32
    assert batch.pos_ids.dtype == np.int32

    ig = int(batch.ignore_index)
    valid_mask = batch.targets != ig
    assert int(valid_mask.sum()) == batch.n_valid_tokens

    if bpe is None:
        assert batch.mode == "byte"
        assert batch.n_raw_bytes == batch.n_valid_tokens
        if batch.n_valid_tokens > 0:
            assert int(batch.targets[valid_mask].min()) >= 0
            assert int(batch.targets[valid_mask].max()) <= 255
    else:
        assert batch.mode == "bpe"
        if batch.n_valid_tokens > 0:
            t_valid = batch.targets[valid_mask]
            assert int(t_valid.min()) >= 0
            assert int(t_valid.max()) < bpe.vocab_size
            expected_bytes = int(bpe.token_byte_lengths(t_valid).sum())
            assert batch.n_raw_bytes == expected_bytes
        else:
            assert batch.n_raw_bytes == 0

    if batch.answer_mask is not None:
        assert batch.answer_mask.shape == (b_sz, s_len)
        assert batch.answer_mask.dtype == np.bool_
        # Answer mask must never be True on ignored target slots
        assert not bool(np.any(batch.answer_mask & (~valid_mask)))
        assert int(batch.answer_mask.sum()) == batch.n_answer_tokens
        if bpe is None:
            assert batch.n_answer_bytes == batch.n_answer_tokens
        elif batch.n_answer_tokens > 0:
            ans_tgts = batch.targets[batch.answer_mask]
            assert batch.n_answer_bytes == int(bpe.token_byte_lengths(ans_tgts).sum())
        else:
            assert batch.n_answer_bytes == 0

    for r in range(b_sz):
        d_row = batch.doc_id[r]
        p_row = batch.pos_ids[r]
        i_row = batch.input_ids[r]
        t_row = batch.targets[r]

        # Padded tail (-1) must appear strictly after all active slots
        pad_idx = np.flatnonzero(d_row < 0)
        if len(pad_idx) > 0:
            first_pad = int(pad_idx[0])
            assert np.all(d_row[first_pad:] == -1)
            assert np.all(t_row[first_pad:] == ig)
            assert np.all(p_row[first_pad:] == 0)
            active_len = first_pad
        else:
            active_len = s_len

        if active_len == 0:
            continue

        # Active doc_id must be non-negative and non-decreasing
        active_docs = d_row[:active_len]
        assert int(active_docs[0]) >= 0
        assert bool(np.all(np.diff(active_docs) >= 0))

        # pos_ids must reset to 0 at t == 0 and at every doc boundary, and increment by 1 inside doc
        assert int(p_row[0]) == 0
        for t in range(active_len - 1):
            if active_docs[t + 1] == active_docs[t]:
                assert int(p_row[t + 1]) == int(p_row[t]) + 1
                # Next-token alignment strictly inside same document
                assert int(t_row[t]) == int(i_row[t + 1])
            else:
                # Document boundary: NO cross-doc target leakage, pos_ids resets to 0
                assert int(t_row[t]) == ig
                assert int(p_row[t + 1]) == 0

        # If padded slots follow the last active token, that document ended inside the row
        if active_len < s_len:
            assert int(t_row[active_len - 1]) == ig


def _blake2b_doc_hashes(split: dp.CorpusSplit) -> set[bytes]:
    out: set[bytes] = set()
    for idx in range(split.num_docs):
        out.add(hashlib.blake2b(split.get_doc_bytes(idx), digest_size=16).digest())
    return out


# ---------------------------------------------------------------------------
# 0. Hard Invariants: Zero PyTorch & Zero Private sleek._* Imports
# ---------------------------------------------------------------------------


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    assert "torch" not in sys.modules
    for fname in ("prepare_corpora.py", "data_pipeline.py", "eval_algorithmic.py"):
        src = (PROJECT_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch.")
                    assert not alias.name.startswith("sleek._")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch.")
                assert not mod.startswith("sleek._")


# ---------------------------------------------------------------------------
# 1. Real Corpora Integrity, UTF-8 Validity, Split Sizes & Zero Hash Overlap
# ---------------------------------------------------------------------------


def test_manifest_and_all_real_corpora_exist_and_utf8_valid() -> None:
    manifest_path = CORPORA_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1

    expected_splits = [
        ("enwik8", "train"),
        ("enwik8", "val"),
        ("enwik8", "test"),
        ("fineweb", "train"),
        ("fineweb", "val"),
        ("nemotron_code", "train"),
        ("nemotron_code", "val"),
        ("mixed", "train"),
        ("mixed", "val"),
    ]

    for corpus_name, split_name in expected_splits:
        cs = dp.load_corpus_split(corpus_name, split_name, corpora_dir=CORPORA_DIR)
        key = f"{corpus_name}_{split_name}"
        assert key in manifest["corpora"]
        m_entry = manifest["corpora"][key]

        assert cs.num_bytes > 0
        assert cs.num_docs > 0
        assert cs.num_bytes == int(m_entry["num_bytes"])
        assert cs.num_docs == int(m_entry["num_docs"])
        assert int(cs.doc_ends[-1]) == cs.num_bytes
        if cs.num_docs > 1:
            assert bool(np.all(np.diff(cs.doc_ends) > 0))

        # Strict UTF-8 check over the full raw byte stream of every split
        bytes(cs.data).decode("utf-8")

        if corpus_name == "mixed":
            assert cs.domains is not None
            assert len(cs.domains) == cs.num_docs
            assert set(np.unique(cs.domains).tolist()) == {0, 1, 2}
            shares = m_entry["domain_shares"]
            assert 0.35 <= shares["fineweb"] <= 0.45
            assert 0.35 <= shares["nemotron_code"] <= 0.45
            assert 0.15 <= shares["enwik8"] <= 0.25


def test_enwik8_exact_canonical_split_sizes() -> None:
    tr = dp.load_corpus_split("enwik8", "train", corpora_dir=CORPORA_DIR)
    va = dp.load_corpus_split("enwik8", "val", corpora_dir=CORPORA_DIR)
    te = dp.load_corpus_split("enwik8", "test", corpora_dir=CORPORA_DIR)
    assert tr.num_bytes == 90_000_000
    assert va.num_bytes == 5_000_000
    assert te.num_bytes == 5_000_000


def test_fineweb_and_nemotron_sizes_and_zero_train_val_hash_overlap() -> None:
    nem_tr = dp.load_corpus_split("nemotron_code", "train", corpora_dir=CORPORA_DIR)
    nem_va = dp.load_corpus_split("nemotron_code", "val", corpora_dir=CORPORA_DIR)
    assert nem_tr.num_bytes >= 60_000_000
    assert nem_va.num_bytes >= 6_000_000

    nem_tr_hashes = _blake2b_doc_hashes(nem_tr)
    nem_va_hashes = _blake2b_doc_hashes(nem_va)
    assert len(nem_tr_hashes) == nem_tr.num_docs
    assert len(nem_va_hashes) == nem_va.num_docs
    assert nem_tr_hashes.isdisjoint(nem_va_hashes), "Nemotron train/val hash overlap detected!"

    fw_tr = dp.load_corpus_split("fineweb", "train", corpora_dir=CORPORA_DIR)
    fw_va = dp.load_corpus_split("fineweb", "val", corpora_dir=CORPORA_DIR)
    assert fw_tr.num_bytes >= 60_000_000
    assert fw_va.num_bytes >= 6_000_000

    fw_tr_hashes = _blake2b_doc_hashes(fw_tr)
    fw_va_hashes = _blake2b_doc_hashes(fw_va)
    assert fw_tr_hashes.isdisjoint(fw_va_hashes), "FineWeb train/val hash overlap detected!"


# ---------------------------------------------------------------------------
# 2. ByteLevelBPE Lossless Round-Trip, Vocab Multiples of 8 & Cartesia BPB Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "expected_vocab"),
    [
        ("mixed_v4096", 4096),
        ("mixed_v8192", 8192),
        ("enwik8_v4096", 4096),
    ],
)
def test_bpe_tokenizers_load_vocab_and_lossless_roundtrip(
    alias: str,
    expected_vocab: int,
) -> None:
    t0 = time.perf_counter()
    bpe = dp.load_bpe_tokenizer(alias, corpora_dir=CORPORA_DIR)
    load_sec = time.perf_counter() - t0
    assert load_sec < 0.5, f"Tokenizer {alias} reload took {load_sec:.3f}s"
    assert bpe.vocab_size == expected_vocab
    assert bpe.vocab_size % 8 == 0

    probes = [
        # English prose
        b"The quick brown fox jumps over 123 lazy dogs; don't forget it's 456+789=1245!\n",
        # Python code
        (
            b"def looped_hnet_step(x, r=4):\n"
            b"    # Multi-line indented Python snippet\n"
            b"    for i in range(r):\n"
            b"        x = x + (i * 0.25)\n"
            b"    return {'out': x, 'ok': True}\n"
        ),
        # Wikipedia XML + rich multi-byte UTF-8 (Latin-ext, Cyrillic, CJK, Greek, Arabic, Math)
        (
            "<page><title>Multilingual UTF-8</title><text>"
            "Français: été naïve résumé; Русский: иерархические сети; "
            "日本語: 動的チャンク分割; Ελληνικά: αβγδΩ; العربية: الشبكات العصبية; "
            "Math: ∀x ∈ ℝ, ∑ᵢ pᵢ log₂(1/pᵢ) ≥ 0; Emoji: 🚀🧠"
            "</text></page>\n"
        ).encode(),
        # Every single raw byte value 0..255
        bytes(range(256)),
        # Empty bytes
        b"",
    ]
    for probe in probes:
        toks = bpe.encode(probe)
        assert bpe.decode(toks) == probe
        if probe:
            assert int(bpe.token_byte_lengths(toks).sum()) == len(probe)

    # Lossless round-trip on real held-out validation documents from all 3 domains
    for domain in ("fineweb", "nemotron_code", "enwik8"):
        val_split = dp.load_corpus_split(domain, "val", corpora_dir=CORPORA_DIR)
        for doc_idx in range(min(5, val_split.num_docs)):
            raw = val_split.get_doc_bytes(doc_idx)[:4096]
            toks = bpe.encode(raw)
            assert bpe.decode(toks) == raw
            assert int(bpe.token_byte_lengths(toks).sum()) == len(raw)

    # Larger BPE compresses held-out English prose significantly better than raw bytes (> 2.0 B/tok)
    fw_val = dp.load_corpus_split("fineweb", "val", corpora_dir=CORPORA_DIR)
    sample_fw = bytes(fw_val.data[:65_536])
    assert bpe.bytes_per_token(sample_fw) > 2.0


def test_bpe_fresh_train_determinism_and_save_load(tmp_path: Path) -> None:
    tiny = dp.load_corpus_split("tiny_ci", "train")
    raw = bytes(tiny.data)
    bpe_a = dp.ByteLevelBPE.train(raw, vocab_size=320, min_freq=2)
    bpe_b = dp.ByteLevelBPE.train(raw, vocab_size=320, min_freq=2)
    assert bpe_a.vocab_size == 320
    assert bpe_a.vocab_size % 8 == 0
    assert bpe_a.merges == bpe_b.merges
    assert bpe_a.decode(bpe_a.encode(raw)) == raw

    out_path = tmp_path / "tiny_bpe.json"
    bpe_a.save(out_path)
    reloaded = dp.ByteLevelBPE.load(out_path)
    assert reloaded.merges == bpe_a.merges
    assert reloaded.encode(raw) == bpe_a.encode(raw)


def test_exact_cartesia_bpb_normalization_math() -> None:
    # Uniform 256-way byte distribution has exact NLL = ln(256) -> 8.0 BPB
    assert math.isclose(dp.compute_byte_bpb(math.log(256.0)), 8.0, rel_tol=0.0, abs_tol=1e-12)

    # Identical total log-likelihood over identical raw bytes must yield identical BPB
    total_nll = 1234.567
    n_raw_bytes = 2000
    n_bpe_tokens = 625
    bpb_byte = dp.compute_byte_bpb(total_nll / n_raw_bytes)
    bpb_bpe = dp.compute_bpe_bpb(total_nll / n_bpe_tokens, n_bpe_tokens, n_raw_bytes)
    bpb_unified = dp.compute_bpb(
        total_nll / n_bpe_tokens, n_valid_tokens=n_bpe_tokens, n_raw_bytes=n_raw_bytes
    )
    expected = total_nll / (n_raw_bytes * math.log(2.0))
    assert math.isclose(bpb_byte, expected, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(bpb_bpe, expected, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(bpb_unified, expected, rel_tol=0.0, abs_tol=1e-12)

    with pytest.raises(ValueError):
        dp.compute_bpe_bpb(1.0, 10, 0)
    with pytest.raises(ValueError):
        dp.compute_bpe_bpb(1.0, -1, 10)


# ---------------------------------------------------------------------------
# 3. Packed Multi-Document Batcher & Paired Eval Batches
# ---------------------------------------------------------------------------


def test_pack_documents_multi_doc_and_long_doc_invariants() -> None:
    bpe = dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=CORPORA_DIR)
    # Mix short docs, medium docs, and a long doc (> seq_len) including exact seq_len+1 edge case
    docs = [
        b"short doc one.\n",
        b"second short doc with code: x = y + 1\n",
        b"A" * 65,  # seq_len + 1 in byte mode -> exercises 1-unit remainder edge case
        b"Third doc with UTF-8: Fran\xc3\xa7ais \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e.\n" * 6,
        b"final tiny doc\n",
    ]

    for tok in (None, bpe):
        batches = dp.pack_documents_to_batches(docs, batch_size=2, seq_len=64, bpe=tok)
        assert len(batches) >= 1
        for batch in batches:
            _assert_packed_batch_invariants(batch, bpe=tok)
            assert batch.n_valid_tokens > 0

        # Total predicted bytes across all batches must equal sum of len(doc) - len(first_unit)
        # because every unit after index 0 of each document is predicted exactly once!
        expected_pred_bytes = 0
        for d in docs:
            if tok is None:
                expected_pred_bytes += len(d) - 1
            else:
                ids = tok.encode_array(d)
                blens = tok.token_byte_lengths(ids)
                expected_pred_bytes += int(blens[1:].sum())
        assert sum(b.n_raw_bytes for b in batches) == expected_pred_bytes


def test_packed_batch_sampler_and_paired_eval_batches() -> None:
    bpe = dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=CORPORA_DIR)
    mixed_val = dp.load_corpus_split("mixed", "val", corpora_dir=CORPORA_DIR)

    for tok in (None, bpe):
        sampler_a = dp.PackedBatchSampler(
            mixed_val, batch_size=4, seq_len=128, bpe=tok, seed=104, shuffle_docs=True
        )
        sampler_b = dp.PackedBatchSampler(
            mixed_val, batch_size=4, seq_len=128, bpe=tok, seed=104, shuffle_docs=True
        )
        for _ in range(3):
            ba = sampler_a.next_batch()
            bb = sampler_b.next_batch()
            _assert_packed_batch_invariants(ba, bpe=tok)
            assert np.array_equal(ba.input_ids, bb.input_ids)
            assert np.array_equal(ba.targets, bb.targets)
            assert np.array_equal(ba.doc_id, bb.doc_id)
            assert np.array_equal(ba.pos_ids, bb.pos_ids)

    paired = dp.build_corpus_eval_batches(
        mixed_val,
        bpe=bpe,
        batch_size=4,
        seq_len_byte=256,
        seq_len_bpe=128,
        max_eval_bytes=16_384,
    )
    assert paired["stats"]["num_docs"] > 0
    assert paired["stats"]["total_span_bytes"] >= 16_384
    assert paired["stats"]["bytes_per_token"] > 2.0
    for b in paired["byte_batches"]:
        _assert_packed_batch_invariants(b, bpe=None)
    for b in paired["bpe_batches"]:
        _assert_packed_batch_invariants(b, bpe=bpe)


# ---------------------------------------------------------------------------
# 4. Cartesia Part 2 Perturbations on Real Held-Out Validation Bytes
# ---------------------------------------------------------------------------


def test_cartesia_perturbations_real_val_and_bpe_fragmentation() -> None:
    bpe = dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=CORPORA_DIR)
    suite_a = dp.build_cartesia_perturbation_suite(
        corpora_dir=CORPORA_DIR,
        bpe=bpe,
        target_bytes_per_regime=24_576,
        seed=104,
    )
    suite_b = dp.build_cartesia_perturbation_suite(
        corpora_dir=CORPORA_DIR,
        bpe=bpe,
        target_bytes_per_regime=24_576,
        seed=104,
    )

    assert tuple(suite_a["regimes"]) == dp.PERTURBATION_REGIMES
    assert suite_a["bpe_vocab_size"] == 4096

    for regime in dp.PERTURBATION_REGIMES:
        ea = suite_a["data"][regime]
        eb = suite_b["data"][regime]
        assert ea["docs"] == eb["docs"], f"Non-deterministic perturbation regime {regime}"
        assert ea["num_docs"] > 0
        assert ea["total_bytes"] >= 16_384
        for doc in ea["docs"]:
            doc.decode("utf-8")

    # Clean baseline fragmentation is identically 1.0x
    assert math.isclose(
        suite_a["data"]["clean"]["bpe_fragmentation"]["fragmentation_blowup"],
        1.0,
        abs_tol=1e-6,
    )

    # Real BPE fragmentation blowup must be strictly > 1.0x on typos, SpongeBob casing, and UTF-8
    for hard_regime in ("typos_10pct", "casing_spongebob", "multilingual_utf8"):
        frag = suite_a["data"][hard_regime]["bpe_fragmentation"]
        assert frag["fragmentation_blowup"] > 1.15, (
            f"Expected significant BPE fragmentation blowup on {hard_regime}, got {frag}"
        )

    # Real multilingual_utf8 extracted from enwik8_val must have substantial non-ASCII density
    m_meta = suite_a["data"]["multilingual_utf8"]["multilingual_meta"]
    assert m_meta["non_ascii_ratio"] >= 0.15
    assert len(m_meta["scripts_present"]) >= 3

    # Paired eval batch conversion succeeds across all 5 regimes
    eval_batches = dp.build_perturbation_eval_batches(
        suite_a, bpe=bpe, batch_size=4, seq_len_byte=256, seq_len_bpe=128
    )
    for regime in dp.PERTURBATION_REGIMES:
        assert len(eval_batches[regime]["byte_batches"]) > 0
        assert len(eval_batches[regime]["bpe_batches"]) > 0
        _assert_packed_batch_invariants(eval_batches[regime]["byte_batches"][0], bpe=None)
        _assert_packed_batch_invariants(eval_batches[regime]["bpe_batches"][0], bpe=bpe)


# ---------------------------------------------------------------------------
# 5. Algorithmic Reasoning Tasks: Disjoint Splits, Verifier, Masks & Scorers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task", algo.ALGO_TASKS)
def test_algorithmic_tasks_disjoint_splits_and_ground_truth_verification(task: str) -> None:
    tr_exs = algo.generate_task_examples(task, "train", n_examples=80, seed=104)
    id_exs = algo.generate_task_examples(task, "id", n_examples=80, seed=104)
    ood_exs = algo.generate_task_examples(task, "ood", n_examples=80, seed=104)

    tr_prompts = {ex.prompt for ex in tr_exs}
    id_prompts = {ex.prompt for ex in id_exs}
    ood_prompts = {ex.prompt for ex in ood_exs}

    assert len(tr_prompts) == 80
    assert len(id_prompts) == 80
    assert len(ood_prompts) == 80
    assert tr_prompts.isdisjoint(id_prompts)
    assert tr_prompts.isdisjoint(ood_prompts)
    assert id_prompts.isdisjoint(ood_prompts)

    # Strict difficulty gap between ID (train/id) and OOD
    max_id_diff = max(ex.difficulty for ex in (*tr_exs, *id_exs))
    min_ood_diff = min(ex.difficulty for ex in ood_exs)
    assert max_id_diff < min_ood_diff

    for split_name, exs in (("train", tr_exs), ("id", id_exs), ("ood", ood_exs)):
        for ex in exs:
            assert algo.verify_algorithmic_doc(task, ex.doc, expected_split=split_name)
            # Negative check: mismatched split fails
            wrong_split = "ood" if split_name != "ood" else "id"
            assert not algo.verify_algorithmic_doc(task, ex.doc, expected_split=wrong_split)
            # Negative check: corrupted answer fails
            corrupted = f"{ex.prompt}{ex.answer}X\n"
            assert not algo.verify_algorithmic_doc(task, corrupted, expected_split=split_name)

            # Answer mask covers strictly bytes after final '=' through '\n'
            mask = ex.answer_mask
            raw = ex.doc_bytes
            eq_idx = raw.rfind(b"=")
            assert not bool(mask[: eq_idx + 1].any())
            assert bool(mask[eq_idx + 1 :].all())
            assert raw[eq_idx + 1 :] == ex.answer_bytes_with_nl


def test_algorithmic_corpus_splits_disjoint_and_eval_batches_byte_and_bpe() -> None:
    bpe = dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=CORPORA_DIR)

    # Load via data_pipeline.load_corpus_split("algorithmic", ...)
    tr_c = dp.load_corpus_split("algorithmic", "train", algo_bytes=20_000, algo_seed=104)
    id_c = dp.load_corpus_split("algorithmic", "id", algo_bytes=12_000, algo_seed=104)
    ood_c = dp.load_corpus_split("algorithmic", "ood", algo_bytes=12_000, algo_seed=104)

    def _prompts(cs: dp.CorpusSplit) -> set[str]:
        out: set[str] = set()
        for i in range(cs.num_docs):
            doc = cs.get_doc_bytes(i).decode("utf-8")
            eq = doc.rfind("=")
            out.add(doc[: eq + 1])
            m = cs.get_doc_answer_mask(i)
            assert m is not None
            assert int(m.sum()) == len(doc.encode("utf-8")) - (eq + 1)
        return out

    p_tr, p_id, p_ood = _prompts(tr_c), _prompts(id_c), _prompts(ood_c)
    assert p_tr.isdisjoint(p_id)
    assert p_tr.isdisjoint(p_ood)
    assert p_id.isdisjoint(p_ood)

    # Full algorithmic eval batches (byte + BPE)
    bundle = algo.build_algorithmic_eval_batches(
        bpe=bpe,
        batch_size=4,
        seq_len_byte=256,
        seq_len_bpe=128,
        n_examples_per_task=32,
        seed=104,
    )
    for split_name in ("id", "ood"):
        for task in algo.ALGO_TASKS:
            entry = bundle["splits"][split_name]["per_task"][task]
            byte_batches = entry["byte_batches"]
            bpe_batches = entry["bpe_batches"]
            assert len(byte_batches) > 0
            assert bpe_batches is not None and len(bpe_batches) > 0
            assert entry["n_byte_answer_bytes"] > 0
            assert entry["n_bpe_answer_tokens"] > 0
            # Exact byte parity across byte and BPE answer spans!
            assert entry["n_bpe_answer_bytes"] == entry["n_byte_answer_bytes"]

            for bb in byte_batches:
                _assert_packed_batch_invariants(bb, bpe=None)
                assert bb.answer_mask is not None
            for tb in bpe_batches:
                _assert_packed_batch_invariants(tb, bpe=bpe)
                assert tb.answer_mask is not None


def test_algorithmic_scorers_oracle_and_uniform() -> None:
    bpe = dp.load_bpe_tokenizer("mixed_v4096", corpora_dir=CORPORA_DIR)
    bundle = algo.build_algorithmic_eval_batches(
        bpe=bpe,
        batch_size=2,
        seq_len_byte=128,
        seq_len_bpe=64,
        n_examples_per_task=8,
        seed=104,
        tasks=("carry_add", "bracket_depth"),
    )

    # 1. Byte batch scoring: uniform logits -> exact 8.0 BPB; oracle logits -> 100% EM, ~0 BPB
    byte_batch = bundle["splits"]["id"]["per_task"]["carry_add"]["byte_batches"][0]
    b_sz, s_len = byte_batch.targets.shape
    unif_logits = np.zeros((b_sz, s_len, 256), dtype=np.float32)
    m_unif = algo.score_answer_span_metrics(unif_logits, byte_batch)
    assert math.isclose(m_unif["answer_bpb"], 8.0, abs_tol=1e-6)
    assert m_unif["n_answer_tokens"] == byte_batch.n_answer_tokens
    assert m_unif["n_answer_bytes"] == byte_batch.n_answer_bytes

    oracle_logits = np.full((b_sz, s_len, 256), -20.0, dtype=np.float32)
    valid = byte_batch.targets != byte_batch.ignore_index
    rr, cc = np.nonzero(valid)
    oracle_logits[rr, cc, byte_batch.targets[rr, cc]] = 20.0
    m_oracle = algo.score_answer_span_metrics(oracle_logits, byte_batch)
    assert m_oracle["teacher_forced_token_acc"] == 1.0
    assert m_oracle["teacher_forced_exact_match"] == 1.0
    assert m_oracle["answer_bpb"] < 1e-4

    # 2. BPE batch scoring: uniform logits -> exact log2(V) * n_ans_tok / n_ans_bytes
    bpe_batch = bundle["splits"]["ood"]["per_task"]["bracket_depth"]["bpe_batches"][0]
    bb_sz, bs_len = bpe_batch.targets.shape
    unif_bpe = np.zeros((bb_sz, bs_len, bpe.vocab_size), dtype=np.float32)
    m_bpe_unif = algo.score_answer_span_metrics(unif_bpe, bpe_batch)
    expected_bpe_bpb = (
        math.log2(float(bpe.vocab_size))
        * float(bpe_batch.n_answer_tokens)
        / float(bpe_batch.n_answer_bytes)
    )
    assert math.isclose(m_bpe_unif["answer_bpb"], expected_bpe_bpb, abs_tol=1e-5)

    # 3. Greedy exact-match evaluator (byte & BPE modes)
    exs = bundle["splits"]["id"]["per_task"]["carry_add"]["examples"]
    truth_by_prompt_byte = {tuple(ex.prompt_bytes): list(ex.answer_bytes_with_nl) for ex in exs}
    res_byte_ok = algo.evaluate_greedy_exact_match(
        exs,
        lambda p_ids, max_new: truth_by_prompt_byte[tuple(p_ids)][:max_new],
        bpe=None,
    )
    assert res_byte_ok["exact_match"] == 1.0

    truth_by_prompt_bpe = {
        tuple(bpe.encode(ex.prompt_bytes)): bpe.encode(ex.answer_bytes_with_nl) for ex in exs
    }
    res_bpe_ok = algo.evaluate_greedy_exact_match(
        exs,
        lambda p_ids, max_new: truth_by_prompt_bpe[tuple(p_ids)][:max_new],
        bpe=bpe,
    )
    assert res_bpe_ok["exact_match"] == 1.0

    res_wrong = algo.evaluate_greedy_exact_match(
        exs,
        lambda _p_ids, _max_new: list(b"WRONG\n"),
        bpe=None,
    )
    assert res_wrong["exact_match"] == 0.0
