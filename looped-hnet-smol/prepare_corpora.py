# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 104 One-Time Real Multi-Domain Byte Corpus & BPE Materializer.

Builds the leak-free binary byte-stream + document-boundary cache under
``/data/agent/sleek/dl/r104_corpora/`` plus ``manifest.json`` with SHA-256 digests:
  1. ``enwik8`` (canonical 90M / 5M / 5M splits from ``enwik8.zip``)
  2. ``fineweb`` (lossless GPT-2 byte-decoded prose from local FineWeb-10B shards)
  3. ``nemotron_code`` (deterministic hash-split multi-language code from local
     Nemotron-Pretraining-Code-v2 Parquet shards via ``/usr/bin/python3`` + ``pyarrow``)
  4. ``mixed`` (40% FineWeb + 40% Nemotron Code + 20% enwik8, preserving ``doc_id``)
  5. Pure-Python ``ByteLevelBPE`` tokenizers:
     - ``bpe_mixed_v4096.json`` (fitted strictly on ``mixed_train``)
     - ``bpe_mixed_v8192.json`` (fitted strictly on ``mixed_train``)
     - ``bpe_enwik8_v4096.json`` (fitted strictly on ``enwik8_train``)

Usage:
  /usr/bin/python3 prepare_corpora.py
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline import DEFAULT_CORPORA_DIR, ByteLevelBPE

ENWIK8_URL: str = "https://mattmahoney.net/dc/enwik8.zip"
ENWIK8_ZIP_PATH: Path = Path("/data/agent/sleek/dl/enwik8/enwik8.zip")
FINEWEB_TRAIN_SHARD: Path = Path("/data/agent/nanogpt-speedrun/data/fineweb_train_000001.bin")
FINEWEB_VAL_SHARD: Path = Path("/data/agent/nanogpt-speedrun/data/fineweb_val_000000.bin")
GPT2_TOKENIZER_GLOB: str = "/data/agent/hf/hub/models--gpt2/snapshots/*/tokenizer.json"
NEMOTRON_PARQUET_GLOB: str = (
    "/data/agent/hf/hub/datasets--nvidia--Nemotron-Pretraining-Code-v2/"
    "snapshots/*/Synthetic-Code/*/*.parquet"
)

FINEWEB_MAGIC: int = 20240520
FINEWEB_EOT_TOKEN: int = 50256


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _doc_blake2b_u64(doc_bytes: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(doc_bytes, digest_size=8).digest(), "little")


def _doc_blake2b_16(doc_bytes: bytes) -> bytes:
    return hashlib.blake2b(doc_bytes, digest_size=16).digest()


def _write_corpus_files(
    out_dir: Path,
    prefix: str,
    chunks: list[bytes],
    doc_ends: list[int],
    domains: list[int] | None = None,
) -> dict[str, Any]:
    bin_path = out_dir / f"{prefix}.bin"
    docs_path = out_dir / f"{prefix}_docs.npy"
    with bin_path.open("wb") as f:
        for ch in chunks:
            f.write(ch)
    ends_arr = np.asarray(doc_ends, dtype=np.int64)
    np.save(docs_path, ends_arr)

    total_bytes = bin_path.stat().st_size
    if len(ends_arr) == 0 or int(ends_arr[-1]) != total_bytes:
        raise RuntimeError(
            f"Corpus offset mismatch for {prefix}: ends[-1]={ends_arr[-1] if len(ends_arr) else None} "
            f"!= file_bytes={total_bytes}"
        )

    entry: dict[str, Any] = {
        "bin_file": bin_path.name,
        "docs_file": docs_path.name,
        "num_bytes": int(total_bytes),
        "num_docs": len(ends_arr),
        "bin_sha256": _sha256_file(bin_path),
        "docs_sha256": _sha256_file(docs_path),
    }
    if domains is not None:
        dom_path = out_dir / f"{prefix}_domains.npy"
        np.save(dom_path, np.asarray(domains, dtype=np.uint8))
        entry["domains_file"] = dom_path.name
        entry["domains_sha256"] = _sha256_file(dom_path)
    return entry


# ---------------------------------------------------------------------------
# 1. enwik8 (Canonical 90M / 5M / 5M Byte-LM Benchmark)
# ---------------------------------------------------------------------------


def _page_end_offsets(raw: bytes) -> list[int]:
    """Compute strictly increasing end offsets at ``<page>`` boundaries covering all of ``raw``."""
    marker = b"<page>"
    n = len(raw)
    ends: list[int] = []
    pos = raw.find(marker, 1)
    while pos != -1:
        ends.append(pos)
        pos = raw.find(marker, pos + len(marker))
    if not ends or ends[-1] != n:
        ends.append(n)
    return ends


def prepare_enwik8(out_dir: Path, zip_path: Path = ENWIK8_ZIP_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"[enwik8] Downloading {ENWIK8_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(ENWIK8_URL, zip_path)
    else:
        print(f"[enwik8] Using cached {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read("enwik8")

    if len(raw) != 100_000_000:
        raise RuntimeError(f"Expected 100,000,000 bytes in enwik8, got {len(raw)}")

    splits = {
        "enwik8_train": raw[0:90_000_000],
        "enwik8_val": raw[90_000_000:95_000_000],
        "enwik8_test": raw[95_000_000:100_000_000],
    }
    info: dict[str, Any] = {}
    samples: list[str] = []
    for name, sl in splits.items():
        # Verify strict UTF-8 validity on canonical byte slices
        sl.decode("utf-8")
        ends = _page_end_offsets(sl)
        info[name] = _write_corpus_files(out_dir, name, [sl], ends)
        if name == "enwik8_val" and len(ends) >= 3:
            for j in range(1, 3):
                s = ends[j - 1]
                e = min(ends[j], s + 220)
                samples.append(sl[s:e].decode("utf-8", errors="replace"))

    dt = time.perf_counter() - t0
    print(f"[enwik8] Materialized 90M/5M/5M splits in {dt:.2f}s")
    for idx, sp in enumerate(samples):
        print(f"  [enwik8 sample {idx}]: {sp[:160]!r}")
    return {"splits": info, "samples": samples}


# ---------------------------------------------------------------------------
# 2. FineWeb-10B (Lossless GPT-2 Byte-Decoded Prose)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


def _load_gpt2_id_to_bytes() -> list[bytes]:
    matches = sorted(glob.glob(GPT2_TOKENIZER_GLOB))
    if not matches:
        raise FileNotFoundError(f"GPT-2 tokenizer.json not found at {GPT2_TOKENIZER_GLOB}")
    tok_path = Path(matches[0])
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    u2b = {v: k for k, v in _gpt2_bytes_to_unicode().items()}
    id_to_bytes: list[bytes] = [b""] * len(vocab)
    for tok_str, tid in vocab.items():
        if int(tid) == FINEWEB_EOT_TOKEN:
            id_to_bytes[int(tid)] = b""
        else:
            id_to_bytes[int(tid)] = bytes(u2b[ch] for ch in tok_str)
    return id_to_bytes


def _decode_fineweb_shard(
    shard_path: Path,
    id_to_bytes: list[bytes],
    *,
    target_bytes: int,
    skip_leading_partial: bool,
    exclude_hashes: set[bytes] | None = None,
) -> tuple[list[bytes], list[int], set[bytes]]:
    hdr = np.fromfile(shard_path, dtype=np.int32, count=256)
    magic, ver, n_tokens = int(hdr[0]), int(hdr[1]), int(hdr[2])
    if magic != FINEWEB_MAGIC or ver != 1:
        raise RuntimeError(
            f"Unexpected FineWeb header in {shard_path}: magic={magic}, ver={ver}, ntok={n_tokens}"
        )

    # Read uint16 token stream via memmap in large chunks until target_bytes reached
    tok_mm = np.memmap(shard_path, dtype=np.uint16, mode="r", offset=256 * 4, shape=(n_tokens,))
    # GPT-2 averages ~4.1 bytes/token, so 30% safety factor covers target_bytes in a single slice
    est_toks = min(n_tokens, int(target_bytes / 3.2) + 500_000)
    toks = np.asarray(tok_mm[:est_toks], dtype=np.uint16)
    eot_positions = np.flatnonzero(toks == FINEWEB_EOT_TOKEN)

    docs: list[bytes] = []
    doc_ends: list[int] = []
    seen_hashes: set[bytes] = set()
    total_b = 0

    start = 0
    if skip_leading_partial and len(eot_positions) > 0:
        start = int(eot_positions[0]) + 1
        eot_iter = eot_positions[1:]
    else:
        eot_iter = eot_positions

    for pos in eot_iter.tolist():
        doc_toks = toks[start:pos]
        start = pos + 1
        if len(doc_toks) < 8:
            continue
        raw = b"".join(id_to_bytes[int(t)] for t in doc_toks.tolist())
        if len(raw) < 32:
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        h = _doc_blake2b_16(raw)
        if h in seen_hashes or (exclude_hashes is not None and h in exclude_hashes):
            continue
        seen_hashes.add(h)
        docs.append(raw)
        total_b += len(raw)
        doc_ends.append(total_b)
        if total_b >= int(target_bytes):
            break

    return docs, doc_ends, seen_hashes


def prepare_fineweb(
    out_dir: Path,
    *,
    train_target_bytes: int = 60_000_000,
    val_target_bytes: int = 6_000_000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    id_to_bytes = _load_gpt2_id_to_bytes()

    train_docs, train_ends, train_hashes = _decode_fineweb_shard(
        FINEWEB_TRAIN_SHARD,
        id_to_bytes,
        target_bytes=train_target_bytes,
        skip_leading_partial=True,
    )
    val_docs, val_ends, _val_hashes = _decode_fineweb_shard(
        FINEWEB_VAL_SHARD,
        id_to_bytes,
        target_bytes=val_target_bytes,
        skip_leading_partial=False,
        exclude_hashes=train_hashes,
    )

    train_info = _write_corpus_files(out_dir, "fineweb_train", train_docs, train_ends)
    val_info = _write_corpus_files(out_dir, "fineweb_val", val_docs, val_ends)

    samples = [d[:220].decode("utf-8") for d in train_docs[:2]]
    val_samples = [d[:220].decode("utf-8") for d in val_docs[:2]]
    dt = time.perf_counter() - t0
    print(
        f"[fineweb] Decoded train={train_info['num_bytes']:,} B ({train_info['num_docs']:,} docs), "
        f"val={val_info['num_bytes']:,} B ({val_info['num_docs']:,} docs) in {dt:.2f}s"
    )
    for idx, sp in enumerate(samples):
        print(f"  [fineweb train sample {idx}]: {sp[:160]!r}")
    for idx, sp in enumerate(val_samples):
        print(f"  [fineweb val sample {idx}]:   {sp[:160]!r}")
    return {
        "splits": {"fineweb_train": train_info, "fineweb_val": val_info},
        "samples": {"train": samples, "val": val_samples},
    }


# ---------------------------------------------------------------------------
# 3. NVIDIA Nemotron-Pretraining-Code-v2 (Multi-Language Real Code)
# ---------------------------------------------------------------------------


def prepare_nemotron_code(
    out_dir: Path,
    *,
    train_target_bytes: int = 60_000_000,
    val_target_bytes: int = 6_000_000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        import pyarrow.parquet as pq
    except ImportError:
        # Delegate strictly the parquet extraction step to /usr/bin/python3
        cmd = [
            "/usr/bin/python3",
            str(Path(__file__).resolve()),
            "--out-dir",
            str(out_dir),
            "--only-nemotron",
            "--train-mb",
            str(train_target_bytes // 1_000_000),
            "--val-mb",
            str(val_target_bytes // 1_000_000),
        ]
        print(f"[nemotron_code] pyarrow absent in {sys.executable}; invoking /usr/bin/python3 ...")
        subprocess.run(cmd, check=True)
        meta_path = out_dir / ".nemotron_meta.json"
        return json.loads(meta_path.read_text(encoding="utf-8"))

    all_parquets = sorted(glob.glob(NEMOTRON_PARQUET_GLOB))
    if not all_parquets:
        raise FileNotFoundError(f"No Nemotron parquet files matched {NEMOTRON_PARQUET_GLOB}")

    # Pick one shard per Synthetic-Code category for balanced multi-language real code
    by_category: dict[str, list[str]] = {}
    for p in all_parquets:
        cat = p.split("/Synthetic-Code/")[1].split("/")[0]
        by_category.setdefault(cat, []).append(p)

    # Order categories to cover pure code + multi-language Q&A + transpilation + code review
    ordered_cats = [
        "synthetic-rewriting",
        "synthetic-transpilation",
        "synthetic-question-answering",
        "synthetic-code-review",
        "synthetic-student-teacher",
    ]
    sources: list[tuple[str, Any]] = []
    for cat in ordered_cats:
        if cat in by_category:
            sources.append((cat, pq.ParquetFile(by_category[cat][0])))

    train_docs: list[bytes] = []
    train_ends: list[int] = []
    val_docs: list[bytes] = []
    val_ends: list[int] = []
    seen_hashes: set[bytes] = set()
    lang_counts_train: Counter[str] = Counter()
    lang_counts_val: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()

    train_bytes = 0
    val_bytes = 0
    rg_cursors = [0] * len(sources)
    rows_per_turn = 1500

    # Round-robin across categories, strictly splitting by blake2b(doc) % 20 == 0 -> val
    while train_bytes < int(train_target_bytes) or val_bytes < int(val_target_bytes):
        made_progress = False
        for s_idx, (cat, pf) in enumerate(sources):
            if rg_cursors[s_idx] >= pf.num_row_groups:
                continue
            rg = rg_cursors[s_idx]
            rg_cursors[s_idx] += 1
            made_progress = True

            tbl = pf.read_row_group(rg, columns=["content", "language"])
            contents = tbl["content"].to_pylist()
            langs = tbl["language"].to_pylist()

            taken = 0
            for text, lang in zip(contents, langs, strict=True):
                if not text or not isinstance(text, str):
                    continue
                raw = text.encode("utf-8")
                if len(raw) < 64:
                    continue
                if not raw.endswith(b"\n"):
                    raw = raw + b"\n"
                h16 = _doc_blake2b_16(raw)
                if h16 in seen_hashes:
                    continue
                seen_hashes.add(h16)

                is_val = (_doc_blake2b_u64(raw) % 20) == 0
                lang_key = str(lang or "Unknown")
                if is_val:
                    if val_bytes < int(val_target_bytes):
                        val_docs.append(raw)
                        val_bytes += len(raw)
                        val_ends.append(val_bytes)
                        lang_counts_val[lang_key] += 1
                        cat_counts[cat] += 1
                        taken += 1
                else:
                    if train_bytes < int(train_target_bytes):
                        train_docs.append(raw)
                        train_bytes += len(raw)
                        train_ends.append(train_bytes)
                        lang_counts_train[lang_key] += 1
                        cat_counts[cat] += 1
                        taken += 1

                if taken >= rows_per_turn and train_bytes >= int(train_target_bytes):
                    # Once train is full, keep scanning row group for remaining val docs (~5%)
                    if val_bytes >= int(val_target_bytes):
                        break
                elif taken >= rows_per_turn and train_bytes < int(train_target_bytes):
                    break

            if train_bytes >= int(train_target_bytes) and val_bytes >= int(val_target_bytes):
                break
        if not made_progress:
            break

    train_info = _write_corpus_files(out_dir, "nemotron_code_train", train_docs, train_ends)
    val_info = _write_corpus_files(out_dir, "nemotron_code_val", val_docs, val_ends)

    samples = [d[:220].decode("utf-8") for d in val_docs[:2]]
    result = {
        "splits": {"nemotron_code_train": train_info, "nemotron_code_val": val_info},
        "languages_train": dict(lang_counts_train.most_common(12)),
        "languages_val": dict(lang_counts_val.most_common(12)),
        "categories": dict(cat_counts),
        "samples": samples,
    }
    (out_dir / ".nemotron_meta.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    dt = time.perf_counter() - t0
    print(
        f"[nemotron_code] Extracted train={train_info['num_bytes']:,} B ({train_info['num_docs']:,} docs), "
        f"val={val_info['num_bytes']:,} B ({val_info['num_docs']:,} docs) in {dt:.2f}s"
    )
    print(f"  [nemotron_code top langs train]: {lang_counts_train.most_common(8)}")
    for idx, sp in enumerate(samples):
        print(f"  [nemotron_code val sample {idx}]: {sp[:160]!r}")
    return result


# ---------------------------------------------------------------------------
# 4. Mixed Multi-Domain Stream (40% FineWeb + 40% Nemotron Code + 20% enwik8)
# ---------------------------------------------------------------------------


def _iter_disk_docs(out_dir: Path, prefix: str) -> tuple[np.memmap, np.ndarray]:
    data = np.memmap(out_dir / f"{prefix}.bin", dtype=np.uint8, mode="r")
    ends = np.load(out_dir / f"{prefix}_docs.npy").astype(np.int64)
    return data, ends


def _build_interleaved_mixed(
    out_dir: Path,
    split: str,
    *,
    target_bytes: int,
    weights: tuple[float, float, float] = (0.40, 0.40, 0.20),
) -> dict[str, Any]:
    """Smooth deficit-weighted interleaving of FineWeb (0), Nemotron Code (1), enwik8 (2)."""
    sources = [
        _iter_disk_docs(out_dir, f"fineweb_{split}"),
        _iter_disk_docs(out_dir, f"nemotron_code_{split}"),
        _iter_disk_docs(out_dir, f"enwik8_{split}"),
    ]
    cursors = [0, 0, 0]
    domain_bytes = [0, 0, 0]
    domain_docs = [0, 0, 0]

    chunks: list[bytes] = []
    doc_ends: list[int] = []
    domains: list[int] = []
    total_b = 0

    while total_b < int(target_bytes):
        # Choose domain with largest deficit (target_share * (total_b + 1) - actual_bytes)
        best_dom = -1
        best_deficit = -1e18
        for d in range(3):
            if cursors[d] >= len(sources[d][1]):
                continue
            deficit = weights[d] * float(total_b + 1) - float(domain_bytes[d])
            if deficit > best_deficit:
                best_deficit = deficit
                best_dom = d
        if best_dom < 0:
            break

        mm, ends = sources[best_dom]
        idx = cursors[best_dom]
        cursors[best_dom] += 1
        s = 0 if idx == 0 else int(ends[idx - 1])
        e = int(ends[idx])
        raw = bytes(mm[s:e])
        if len(raw) < 2:
            continue
        chunks.append(raw)
        total_b += len(raw)
        doc_ends.append(total_b)
        domains.append(best_dom)
        domain_bytes[best_dom] += len(raw)
        domain_docs[best_dom] += 1

    info = _write_corpus_files(out_dir, f"mixed_{split}", chunks, doc_ends, domains=domains)
    info["domain_bytes"] = {
        "fineweb": domain_bytes[0],
        "nemotron_code": domain_bytes[1],
        "enwik8": domain_bytes[2],
    }
    info["domain_shares"] = {
        "fineweb": round(domain_bytes[0] / max(1, total_b), 4),
        "nemotron_code": round(domain_bytes[1] / max(1, total_b), 4),
        "enwik8": round(domain_bytes[2] / max(1, total_b), 4),
    }
    info["domain_docs"] = {
        "fineweb": domain_docs[0],
        "nemotron_code": domain_docs[1],
        "enwik8": domain_docs[2],
    }
    return info


def prepare_mixed(
    out_dir: Path,
    *,
    train_target_bytes: int = 100_000_000,
    val_target_bytes: int = 10_000_000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_info = _build_interleaved_mixed(out_dir, "train", target_bytes=train_target_bytes)
    val_info = _build_interleaved_mixed(out_dir, "val", target_bytes=val_target_bytes)
    dt = time.perf_counter() - t0
    print(
        f"[mixed] Built mixed_train={train_info['num_bytes']:,} B {train_info['domain_shares']}, "
        f"mixed_val={val_info['num_bytes']:,} B {val_info['domain_shares']} in {dt:.2f}s"
    )
    return {"mixed_train": train_info, "mixed_val": val_info}


# ---------------------------------------------------------------------------
# 5. Fair Lossless Pure-Python ByteLevelBPE Tokenizers (Train-Only!)
# ---------------------------------------------------------------------------


def _sample_strided_train_slice(bin_path: Path, slice_bytes: int, n_windows: int = 64) -> bytes:
    """Deterministically sample ``slice_bytes`` spread evenly across a training ``.bin`` file."""
    mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
    total = len(mm)
    if total <= slice_bytes:
        return bytes(mm)
    win = max(1024, slice_bytes // n_windows)
    stride = (total - win) // max(1, n_windows - 1)
    parts = [bytes(mm[i * stride : i * stride + win]) for i in range(n_windows)]
    return b"".join(parts)[:slice_bytes]


def _verify_bpe_roundtrip(bpe: ByteLevelBPE) -> None:
    probes = [
        b"The quick brown fox jumps over 123 lazy dogs, while 456+789=1245!\n",
        b"def looped_hnet(x, r=4):\n    for i in range(r):\n        x = block(x)\n    return x\n",
        (b"<page><title>UTF-8</title><text>Fran\xc3\xa7ais \xd0\xa0\xd1\x83\xd1\x81\xd1\x81\xd0\xba\xd0\xb8\xd0\xb9 "
        b"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xce\x95\xce\xbb\xce\xbb\xce\xb7\xce\xbd\xce\xb9\xce\xba\xce\xac "
        b"\xd8\xa7\xd9\x84\xd8\xb9\xd8\xb1\xd8\xa8\xd9\x8a\xd8\xa9 \xe2\x88\x80x \xe2\x88\x88 \xe2\x84\x9d</text></page>\n"),
        bytes(range(256)),
    ]
    for probe in probes:
        toks = bpe.encode(probe)
        dec = bpe.decode(toks)
        if dec != probe:
            raise AssertionError(f"BPE round-trip mismatch on probe of len {len(probe)}")


def prepare_tokenizers(out_dir: Path) -> dict[str, Any]:
    specs = [
        ("bpe_mixed_v4096.json", "mixed_train.bin", 4096, 6_000_000),
        ("bpe_mixed_v8192.json", "mixed_train.bin", 8192, 8_000_000),
        ("bpe_enwik8_v4096.json", "enwik8_train.bin", 4096, 6_000_000),
    ]
    eval_probes: dict[str, bytes] = {}
    for domain in ("fineweb_val", "nemotron_code_val", "enwik8_val", "mixed_val"):
        mm = np.memmap(out_dir / f"{domain}.bin", dtype=np.uint8, mode="r")
        eval_probes[domain] = bytes(mm[: min(len(mm), 262_144)])

    tok_manifest: dict[str, Any] = {}
    for fname, train_bin, vocab_sz, slice_bytes in specs:
        t0 = time.perf_counter()
        train_slice = _sample_strided_train_slice(out_dir / train_bin, slice_bytes=slice_bytes)
        slice_sha = hashlib.sha256(train_slice).hexdigest()
        bpe = ByteLevelBPE.train(
            train_slice,
            vocab_size=vocab_sz,
            min_freq=2,
            metadata={
                "train_source": train_bin,
                "train_slice_bytes": len(train_slice),
                "train_slice_sha256": slice_sha,
            },
        )
        fit_sec = time.perf_counter() - t0
        if bpe.vocab_size != vocab_sz:
            raise RuntimeError(f"Expected exact vocab_size={vocab_sz}, got {bpe.vocab_size}")
        if bpe.vocab_size % 8 != 0:
            raise RuntimeError(f"Vocab size {bpe.vocab_size} is not a multiple of 8")
        _verify_bpe_roundtrip(bpe)

        # Measure per-domain compression ratios on held-out val probes
        bpt_by_domain = {
            dom: round(bpe.bytes_per_token(probe), 4) for dom, probe in eval_probes.items()
        }
        bpe.metadata["val_bytes_per_token"] = bpt_by_domain
        out_path = out_dir / fname
        bpe.save(out_path)

        # Verify < 0.1s reload
        t_load = time.perf_counter()
        reloaded = ByteLevelBPE.load(out_path)
        load_sec = time.perf_counter() - t_load
        assert reloaded.vocab_size == vocab_sz

        tok_manifest[fname] = {
            "vocab_size": bpe.vocab_size,
            "train_source": train_bin,
            "train_slice_bytes": len(train_slice),
            "fit_seconds": round(fit_sec, 3),
            "load_seconds": round(load_sec, 4),
            "sha256": _sha256_file(out_path),
            "val_bytes_per_token": bpt_by_domain,
        }
        print(
            f"[BPE] {fname}: V={bpe.vocab_size}, fit={fit_sec:.2f}s, load={load_sec * 1e3:.1f}ms, "
            f"val B/tok={bpt_by_domain}"
        )

    return tok_manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Materialize Round 104 multi-domain byte corpora & BPE")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_CORPORA_DIR))
    ap.add_argument("--train-mb", type=int, default=60, help="Target MB for FineWeb & Nemotron train")
    ap.add_argument("--val-mb", type=int, default=6, help="Target MB for FineWeb & Nemotron val")
    ap.add_argument("--mixed-train-mb", type=int, default=100, help="Target MB for mixed_train")
    ap.add_argument("--mixed-val-mb", type=int, default=10, help="Target MB for mixed_val")
    ap.add_argument("--only-nemotron", action="store_true", help="Internal flag: extract Nemotron only")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_b = int(args.train_mb) * 1_000_000
    val_b = int(args.val_mb) * 1_000_000

    if args.only_nemotron:
        prepare_nemotron_code(out_dir, train_target_bytes=train_b, val_target_bytes=val_b)
        return 0

    t_all = time.perf_counter()
    enwik_res = prepare_enwik8(out_dir)
    fw_res = prepare_fineweb(out_dir, train_target_bytes=train_b, val_target_bytes=val_b)
    nem_res = prepare_nemotron_code(out_dir, train_target_bytes=train_b, val_target_bytes=val_b)
    mixed_res = prepare_mixed(
        out_dir,
        train_target_bytes=int(args.mixed_train_mb) * 1_000_000,
        val_target_bytes=int(args.mixed_val_mb) * 1_000_000,
    )
    tok_res = prepare_tokenizers(out_dir)

    manifest = {
        "schema_version": 1,
        "corpora_dir": str(out_dir),
        "corpora": {
            **enwik_res["splits"],
            **fw_res["splits"],
            **nem_res["splits"],
            **mixed_res,
        },
        "nemotron_stats": {
            "languages_train": nem_res["languages_train"],
            "languages_val": nem_res["languages_val"],
            "categories": nem_res["categories"],
        },
        "tokenizers": tok_res,
        "samples": {
            "enwik8_val": enwik_res["samples"],
            "fineweb_train": fw_res["samples"]["train"],
            "fineweb_val": fw_res["samples"]["val"],
            "nemotron_code_val": nem_res["samples"],
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Remove temporary nemotron meta if created
    tmp_meta = out_dir / ".nemotron_meta.json"
    if tmp_meta.exists():
        tmp_meta.unlink()

    print(f"\n[DONE] Wrote {manifest_path} in {time.perf_counter() - t_all:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
