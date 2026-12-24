# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Multi-Domain Byte Corpus & Byte-Level BPE Materializer (R104 & R109 300 MB Chinchilla Scale).

100% PyTorch-free, zero private ``sleek._*`` imports (Python stdlib + ``numpy`` + ``pyarrow`` for
Parquet extraction).

Profiles:
  - ``r109_300m`` -> ``/data/agent/sleek/dl/r109_corpora_300m/``:
      * ``mixed_train.bin``: ``300.0 MB`` (``120 MB`` FineWeb-10B prose + ``120 MB`` multi-language
        code from ``nvidia/Nemotron-Pretraining-Code-v2/Synthetic-Code`` + ``60 MB`` ``enwik8`` train)
      * ``mixed_val.bin``: ``6.0 MB`` (``2.0 MB`` FineWeb val + ``2.0 MB`` code val + ``2.0 MB``
        ``enwik8`` val — strictly hash-disjoint from train)
      * Separate domain splits: ``fineweb_{train,val}.bin``, ``code_{train,val}.bin`` (hardlinked
        as ``nemotron_code_{train,val}.bin``), and canonical ``enwik8_{train,val,test}.bin``
        (``90.0 MB / 5.0 MB / 5.0 MB``)
      * Lossless ``ByteLevelBPE`` tokenizers fitted strictly on train slices:
        - ``bpe_v16384.json`` (``V=16,384`` fitted on ``32 MB`` of ``mixed_train.bin``)
        - ``bpe_mixed_v8192.json`` (``V=8,192``)
        - ``bpe_mixed_v4096.json`` (``V=4,096``)
        - ``bpe_enwik8_v4096.json`` (``V=4,096``)
  - ``r104`` -> ``/data/agent/sleek/dl/r104_corpora/`` (legacy 100 MB mixed profile).

Usage (wrap ``--workers >= 8`` in ``gpu_gate.py --cpu-only --cpus 12``):
  /usr/bin/python3 prepare_corpora.py --profile r109_300m --workers 12
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from data_pipeline import DEFAULT_CORPORA_300M_DIR, DEFAULT_CORPORA_DIR, ByteLevelBPE

ENWIK8_URL: str = "https://mattmahoney.net/dc/enwik8.zip"
ENWIK8_ZIP_PATH: Path = Path("/data/agent/sleek/dl/enwik8/enwik8.zip")
FINEWEB_TRAIN_GLOBS: tuple[str, ...] = (
    "/data/agent/nanogpt-speedrun/data/fineweb10B/fineweb_train_*.bin",
    "/data/agent/nanogpt-speedrun/data/fineweb_train_*.bin",
)
FINEWEB_VAL_CANDIDATES: tuple[Path, ...] = (
    Path("/data/agent/nanogpt-speedrun/data/fineweb10B/fineweb_val_000000.bin"),
    Path("/data/agent/nanogpt-speedrun/data/fineweb_val_000000.bin"),
)
GPT2_TOKENIZER_GLOB: str = "/data/agent/hf/hub/models--gpt2/snapshots/*/tokenizer.json"
NEMOTRON_PARQUET_GLOB: str = (
    "/data/agent/hf/hub/datasets--nvidia--Nemotron-Pretraining-Code-v2/"
    "snapshots/*/Synthetic-Code/*/*.parquet"
)
SMOLLM_PYTHON_EDU_GLOB: str = (
    "/data/agent/hf/hub/datasets--HuggingFaceTB--smollm-corpus/"
    "snapshots/*/python-edu/*.parquet"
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


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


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


def _hash_disk_docs(out_dir: Path, prefix: str) -> set[bytes]:
    mm = np.memmap(out_dir / f"{prefix}.bin", dtype=np.uint8, mode="r")
    ends = np.load(out_dir / f"{prefix}_docs.npy").astype(np.int64)
    out: set[bytes] = set()
    prev = 0
    for e in ends.tolist():
        out.add(_doc_blake2b_16(bytes(mm[prev:e])))
        prev = e
    return out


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
    return {
        "splits": info,
        "samples": samples,
        "source_path": str(zip_path),
    }


# ---------------------------------------------------------------------------
# 2. FineWeb-10B (Lossless GPT-2 Byte-Decoded Prose, Parallelized)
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


def _discover_fineweb_shards() -> tuple[list[Path], Path]:
    train_shards: list[Path] = []
    for pat in FINEWEB_TRAIN_GLOBS:
        matches = sorted(glob.glob(pat))
        if matches:
            train_shards = [Path(p) for p in matches]
            break
    if not train_shards:
        raise FileNotFoundError(f"No FineWeb train shards matched {FINEWEB_TRAIN_GLOBS}")
    val_shard: Path | None = None
    for cand in FINEWEB_VAL_CANDIDATES:
        if cand.exists():
            val_shard = cand
            break
    if val_shard is None:
        raise FileNotFoundError(f"No FineWeb val shard found in {FINEWEB_VAL_CANDIDATES}")
    return train_shards, val_shard


_WORKER_GPT2_ID_TO_BYTES: list[bytes] | None = None


def _init_fineweb_worker(id_to_bytes: list[bytes]) -> None:
    global _WORKER_GPT2_ID_TO_BYTES
    _WORKER_GPT2_ID_TO_BYTES = id_to_bytes


def _decode_fineweb_slice_worker(
    args: tuple[str, int, int, bool],
) -> list[tuple[bytes, bytes]]:
    """Decode one EOT-aligned token slice into ``(raw_utf8_bytes, blake2b_16)`` pairs."""
    shard_str, start_tok, end_tok, skip_leading_partial = args
    id_to_bytes = _WORKER_GPT2_ID_TO_BYTES
    if id_to_bytes is None:
        id_to_bytes = _load_gpt2_id_to_bytes()
    shard_path = Path(shard_str)
    hdr = np.fromfile(shard_path, dtype=np.int32, count=256)
    n_tokens = int(hdr[2])
    tok_mm = np.memmap(shard_path, dtype=np.uint16, mode="r", offset=256 * 4, shape=(n_tokens,))
    toks = np.asarray(tok_mm[start_tok:end_tok], dtype=np.uint16)
    eot_positions = np.flatnonzero(toks == FINEWEB_EOT_TOKEN)

    out: list[tuple[bytes, bytes]] = []
    cur = 0
    if skip_leading_partial and len(eot_positions) > 0:
        cur = int(eot_positions[0]) + 1
        eot_iter = eot_positions[1:]
    else:
        eot_iter = eot_positions

    for pos in eot_iter.tolist():
        doc_toks = toks[cur:pos]
        cur = pos + 1
        if len(doc_toks) < 8:
            continue
        raw = b"".join(id_to_bytes[int(t)] for t in doc_toks.tolist())
        if len(raw) < 32:
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        out.append((raw, _doc_blake2b_16(raw)))
    return out


def _decode_fineweb_shards(
    shard_paths: list[Path],
    id_to_bytes: list[bytes],
    *,
    target_bytes: int,
    skip_leading_partial: bool,
    exclude_hashes: set[bytes] | None = None,
    workers: int = 1,
) -> tuple[list[bytes], list[int], set[bytes], list[str]]:
    docs: list[bytes] = []
    doc_ends: list[int] = []
    seen_hashes: set[bytes] = set()
    used_shards: list[str] = []
    total_b = 0
    n_workers = max(1, int(workers))

    for shard_idx, shard_path in enumerate(shard_paths):
        if total_b >= int(target_bytes):
            break
        hdr = np.fromfile(shard_path, dtype=np.int32, count=256)
        magic, ver, n_tokens = int(hdr[0]), int(hdr[1]), int(hdr[2])
        if magic != FINEWEB_MAGIC or ver != 1:
            raise RuntimeError(
                f"Unexpected FineWeb header in {shard_path}: magic={magic}, ver={ver}, ntok={n_tokens}"
            )
        used_shards.append(str(shard_path))
        rem_bytes = int(target_bytes) - total_b
        # GPT-2 averages ~4.1 bytes/token; 1.35x safety margin covers target in one pass
        est_toks = min(n_tokens, int(rem_bytes / 3.0) + 600_000)

        tok_mm = np.memmap(shard_path, dtype=np.uint16, mode="r", offset=256 * 4, shape=(n_tokens,))
        # Partition [0, est_toks) on exact EOT token boundaries so parallel output == serial output!
        if n_workers > 1 and est_toks >= 2_000_000:
            n_chunks = min(n_workers, max(2, est_toks // 1_500_000))
            step = est_toks // n_chunks
            bounds: list[int] = [0]
            for ci in range(1, n_chunks):
                approx = ci * step
                window = np.asarray(tok_mm[approx : min(est_toks, approx + 100_000)], dtype=np.uint16)
                rel = np.flatnonzero(window == FINEWEB_EOT_TOKEN)
                if len(rel) > 0:
                    bounds.append(approx + int(rel[0]) + 1)
            bounds.append(est_toks)
            bounds = sorted(set(bounds))
            tasks = [
                (
                    str(shard_path),
                    bounds[i],
                    bounds[i + 1],
                    bool(skip_leading_partial and shard_idx == 0 and i == 0),
                )
                for i in range(len(bounds) - 1)
                if bounds[i + 1] > bounds[i]
            ]
            with ProcessPoolExecutor(
                max_workers=min(n_workers, len(tasks)),
                initializer=_init_fineweb_worker,
                initargs=(id_to_bytes,),
            ) as pool:
                chunk_results = list(pool.map(_decode_fineweb_slice_worker, tasks))
        else:
            _init_fineweb_worker(id_to_bytes)
            chunk_results = [
                _decode_fineweb_slice_worker(
                    (str(shard_path), 0, est_toks, bool(skip_leading_partial and shard_idx == 0))
                )
            ]

        for items in chunk_results:
            for raw, h in items:
                if h in seen_hashes or (exclude_hashes is not None and h in exclude_hashes):
                    continue
                seen_hashes.add(h)
                docs.append(raw)
                total_b += len(raw)
                doc_ends.append(total_b)
                if total_b >= int(target_bytes):
                    break
            if total_b >= int(target_bytes):
                break

    return docs, doc_ends, seen_hashes, used_shards


def prepare_fineweb(
    out_dir: Path,
    *,
    train_target_bytes: int = 60_000_000,
    val_target_bytes: int = 6_000_000,
    workers: int = 1,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    id_to_bytes = _load_gpt2_id_to_bytes()
    train_shards, val_shard = _discover_fineweb_shards()

    train_docs, train_ends, train_hashes, used_train_shards = _decode_fineweb_shards(
        train_shards,
        id_to_bytes,
        target_bytes=train_target_bytes,
        skip_leading_partial=True,
        workers=workers,
    )
    val_docs, val_ends, _val_hashes, used_val_shards = _decode_fineweb_shards(
        [val_shard],
        id_to_bytes,
        target_bytes=val_target_bytes,
        skip_leading_partial=False,
        exclude_hashes=train_hashes,
        workers=min(workers, 4),
    )

    train_info = _write_corpus_files(out_dir, "fineweb_train", train_docs, train_ends)
    val_info = _write_corpus_files(out_dir, "fineweb_val", val_docs, val_ends)

    samples = [d[:220].decode("utf-8") for d in train_docs[:2]]
    val_samples = [d[:220].decode("utf-8") for d in val_docs[:2]]
    dt = time.perf_counter() - t0
    print(
        f"[fineweb] Decoded train={train_info['num_bytes']:,} B ({train_info['num_docs']:,} docs), "
        f"val={val_info['num_bytes']:,} B ({val_info['num_docs']:,} docs) in {dt:.2f}s (workers={workers})"
    )
    for idx, sp in enumerate(samples):
        print(f"  [fineweb train sample {idx}]: {sp[:160]!r}")
    for idx, sp in enumerate(val_samples):
        print(f"  [fineweb val sample {idx}]:   {sp[:160]!r}")
    return {
        "splits": {"fineweb_train": train_info, "fineweb_val": val_info},
        "samples": {"train": samples, "val": val_samples},
        "source_shards": {"train": used_train_shards, "val": used_val_shards},
    }


# ---------------------------------------------------------------------------
# 3. Multi-Language Code (NVIDIA Nemotron-Pretraining-Code-v2 Synthetic-Code)
# ---------------------------------------------------------------------------


def _inspect_smollm_python_edu_status() -> dict[str, Any]:
    """Document exact local status of HuggingFaceTB/smollm-corpus python-edu shards."""
    matches = sorted(glob.glob(SMOLLM_PYTHON_EDU_GLOB))
    if not matches:
        return {"present": False, "has_code_text": False, "note": "Not cached locally."}
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(matches[0])
        cols = list(pf.schema.names)
        has_text = any(c in cols for c in ("text", "content", "code"))
        return {
            "present": True,
            "num_shards": len(matches),
            "columns": cols,
            "has_code_text": has_text,
            "note": (
                "Local python-edu Parquet shards contain Software Heritage blob_id metadata only "
                "(no source code text column); code bytes are sourced from local "
                "nvidia/Nemotron-Pretraining-Code-v2/Synthetic-Code Parquet shards."
                if not has_text
                else "Local python-edu shards contain source code text."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {"present": True, "has_code_text": False, "note": f"Could not inspect: {exc}"}


def prepare_nemotron_code(
    out_dir: Path,
    *,
    train_target_bytes: int = 60_000_000,
    val_target_bytes: int = 6_000_000,
    workers: int = 1,
    write_code_alias: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        import pyarrow.parquet as pq
    except ImportError:
        cmd = [
            "/usr/bin/python3",
            str(Path(__file__).resolve()),
            "--out-dir",
            str(out_dir),
            "--only-nemotron",
            "--train-mb",
            str(max(1, (int(train_target_bytes) + 999_999) // 1_000_000)),
            "--val-mb",
            str(max(1, (int(val_target_bytes) + 999_999) // 1_000_000)),
            "--workers",
            str(max(1, int(workers))),
        ]
        if write_code_alias:
            cmd.append("--write-code-alias")
        print(f"[code/nemotron] pyarrow absent in {sys.executable}; invoking /usr/bin/python3 ...")
        subprocess.run(cmd, check=True)
        meta_path = out_dir / ".nemotron_meta.json"
        return json.loads(meta_path.read_text(encoding="utf-8"))

    smollm_status = _inspect_smollm_python_edu_status()
    all_parquets = sorted(glob.glob(NEMOTRON_PARQUET_GLOB))
    if not all_parquets:
        raise FileNotFoundError(f"No Nemotron parquet files matched {NEMOTRON_PARQUET_GLOB}")

    by_category: dict[str, list[str]] = {}
    for p in all_parquets:
        cat = p.split("/Synthetic-Code/")[1].split("/")[0]
        by_category.setdefault(cat, []).append(p)

    # Order categories to cover pure rewritten/transpiled source code + multi-language QA/review/dialogue
    ordered_cats = [
        "synthetic-rewriting",
        "synthetic-transpilation",
        "synthetic-question-answering",
        "synthetic-code-review",
        "synthetic-student-teacher",
    ]
    sources: list[tuple[str, str, Any]] = []
    for cat in ordered_cats:
        if cat in by_category:
            p0 = by_category[cat][0]
            sources.append((cat, p0, pq.ParquetFile(p0)))

    def _read_rg(
        item: tuple[int, str, Any, int],
    ) -> tuple[int, str, list[str | None], list[str | None]]:
        s_idx, cat, pf, rg = item
        tbl = pf.read_row_group(rg, columns=["content", "language"])
        return s_idx, cat, tbl["content"].to_pylist(), tbl["language"].to_pylist()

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
    rows_per_turn = max(1500, int(train_target_bytes // 30_000))
    n_threads = max(1, min(int(workers), len(sources)))

    # Parallel Parquet row-group prefetch across categories, deterministic round-robin ingestion!
    while train_bytes < int(train_target_bytes) or val_bytes < int(val_target_bytes):
        batch_jobs: list[tuple[int, str, Any, int]] = []
        for s_idx, (cat, _path, pf) in enumerate(sources):
            if rg_cursors[s_idx] < pf.num_row_groups:
                batch_jobs.append((s_idx, cat, pf, rg_cursors[s_idx]))
                rg_cursors[s_idx] += 1
        if not batch_jobs:
            break

        if n_threads > 1 and len(batch_jobs) > 1:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                rg_results = list(pool.map(_read_rg, batch_jobs))
        else:
            rg_results = [_read_rg(job) for job in batch_jobs]

        for _s_idx, cat, contents, langs in rg_results:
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

                # Strict deterministic 5% validation hash split (zero train/val leakage)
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
                    if val_bytes >= int(val_target_bytes):
                        break
                elif taken >= rows_per_turn and train_bytes < int(train_target_bytes):
                    break

            if train_bytes >= int(train_target_bytes) and val_bytes >= int(val_target_bytes):
                break

    train_info = _write_corpus_files(out_dir, "nemotron_code_train", train_docs, train_ends)
    val_info = _write_corpus_files(out_dir, "nemotron_code_val", val_docs, val_ends)

    splits_out: dict[str, Any] = {
        "nemotron_code_train": train_info,
        "nemotron_code_val": val_info,
    }
    if write_code_alias:
        for sp_name, base_info in (("train", train_info), ("val", val_info)):
            _link_or_copy(out_dir / f"nemotron_code_{sp_name}.bin", out_dir / f"code_{sp_name}.bin")
            _link_or_copy(
                out_dir / f"nemotron_code_{sp_name}_docs.npy",
                out_dir / f"code_{sp_name}_docs.npy",
            )
            splits_out[f"code_{sp_name}"] = {
                **base_info,
                "bin_file": f"code_{sp_name}.bin",
                "docs_file": f"code_{sp_name}_docs.npy",
                "alias_of": f"nemotron_code_{sp_name}",
            }

    samples = [d[:220].decode("utf-8") for d in val_docs[:2]]
    result = {
        "splits": splits_out,
        "languages_train": dict(lang_counts_train.most_common(12)),
        "languages_val": dict(lang_counts_val.most_common(12)),
        "categories": dict(cat_counts),
        "source_files": {cat: path for cat, path, _pf in sources},
        "smollm_python_edu_status": smollm_status,
        "samples": samples,
    }
    (out_dir / ".nemotron_meta.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    dt = time.perf_counter() - t0
    print(
        f"[code/nemotron] Extracted train={train_info['num_bytes']:,} B ({train_info['num_docs']:,} docs), "
        f"val={val_info['num_bytes']:,} B ({val_info['num_docs']:,} docs) in {dt:.2f}s (threads={n_threads})"
    )
    print(f"  [code top langs train]: {lang_counts_train.most_common(8)}")
    for idx, sp in enumerate(samples):
        print(f"  [code val sample {idx}]: {sp[:160]!r}")
    return result


# ---------------------------------------------------------------------------
# 4. Mixed Multi-Domain Stream (FineWeb + Code + enwik8)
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
    """Smooth deficit-weighted interleaving of FineWeb (0), Code (1), and enwik8 (2)."""
    code_prefix = (
        f"code_{split}" if (out_dir / f"code_{split}.bin").exists() else f"nemotron_code_{split}"
    )
    sources = [
        _iter_disk_docs(out_dir, f"fineweb_{split}"),
        _iter_disk_docs(out_dir, code_prefix),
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

    if total_b < int(target_bytes):
        raise RuntimeError(
            f"mixed_{split} ran short of source documents: got {total_b:,} B < target {target_bytes:,} B "
            f"(domain_bytes={domain_bytes})"
        )

    info = _write_corpus_files(out_dir, f"mixed_{split}", chunks, doc_ends, domains=domains)
    info["target_weights"] = {
        "fineweb": round(weights[0], 6),
        "code": round(weights[1], 6),
        "nemotron_code": round(weights[1], 6),
        "enwik8": round(weights[2], 6),
    }
    info["domain_bytes"] = {
        "fineweb": domain_bytes[0],
        "code": domain_bytes[1],
        "nemotron_code": domain_bytes[1],
        "enwik8": domain_bytes[2],
    }
    info["domain_shares"] = {
        "fineweb": round(domain_bytes[0] / max(1, total_b), 4),
        "code": round(domain_bytes[1] / max(1, total_b), 4),
        "nemotron_code": round(domain_bytes[1] / max(1, total_b), 4),
        "enwik8": round(domain_bytes[2] / max(1, total_b), 4),
    }
    info["domain_docs"] = {
        "fineweb": domain_docs[0],
        "code": domain_docs[1],
        "nemotron_code": domain_docs[1],
        "enwik8": domain_docs[2],
    }
    return info


def prepare_mixed(
    out_dir: Path,
    *,
    train_target_bytes: int = 100_000_000,
    val_target_bytes: int = 10_000_000,
    train_weights: tuple[float, float, float] = (0.40, 0.40, 0.20),
    val_weights: tuple[float, float, float] = (0.40, 0.40, 0.20),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_info = _build_interleaved_mixed(
        out_dir, "train", target_bytes=train_target_bytes, weights=train_weights
    )
    val_info = _build_interleaved_mixed(
        out_dir, "val", target_bytes=val_target_bytes, weights=val_weights
    )

    # Hard verification: zero document-level hash overlap between train and val!
    tr_h = _hash_disk_docs(out_dir, "mixed_train")
    va_h = _hash_disk_docs(out_dir, "mixed_val")
    overlap = len(tr_h & va_h)
    if overlap != 0:
        raise RuntimeError(f"Detected {overlap} overlapping documents between mixed_train and mixed_val!")
    train_info["train_val_hash_overlap"] = 0
    val_info["train_val_hash_overlap"] = 0

    dt = time.perf_counter() - t0
    print(
        f"[mixed] Built mixed_train={train_info['num_bytes']:,} B {train_info['domain_shares']}, "
        f"mixed_val={val_info['num_bytes']:,} B {val_info['domain_shares']} "
        f"(overlap=0) in {dt:.2f}s"
    )
    return {"mixed_train": train_info, "mixed_val": val_info}


# ---------------------------------------------------------------------------
# 5. Fair Lossless Pure-Python ByteLevelBPE Tokenizers (Train-Only, Parallel!)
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
        (
            b"<page><title>UTF-8</title><text>Fran\xc3\xa7ais \xd0\xa0\xd1\x83\xd1\x81\xd1\x81\xd0\xba\xd0\xb8\xd0\xb9 "
            b"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xce\x95\xce\xbb\xce\xbb\xce\xb7\xce\xbd\xce\xb9\xce\xba\xce\xac "
            b"\xd8\xa7\xd9\x84\xd8\xb9\xd8\xb1\xd8\xa8\xd9\x8a\xd8\xa9 \xe2\x88\x80x \xe2\x88\x88 \xe2\x84\x9d</text></page>\n"
        ),
        bytes(range(256)),
    ]
    for probe in probes:
        toks = bpe.encode(probe)
        dec = bpe.decode(toks)
        if dec != probe:
            raise AssertionError(f"BPE round-trip mismatch on probe of len {len(probe)}")


def _fit_one_tokenizer_worker(
    args: tuple[str, str, str, int, int, list[tuple[str, str]], int | None, str | None],
) -> tuple[str, dict[str, Any]]:
    """Worker process that trains, verifies, evaluates, and saves one ByteLevelBPE tokenizer."""
    out_dir_str, fname, train_bin, vocab_sz, slice_bytes, eval_files, eval_cap, alias_fname = args
    out_dir = Path(out_dir_str)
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

    # Measure empirical bytes/token on held-out val/test splits (full split when eval_cap is None)
    bpt_by_domain: dict[str, float] = {}
    eval_bytes_measured: dict[str, int] = {}
    for dom_label, bin_name in eval_files:
        p = out_dir / bin_name
        if not p.exists():
            continue
        mm = np.memmap(p, dtype=np.uint8, mode="r")
        n_b = len(mm) if eval_cap is None else min(len(mm), int(eval_cap))
        probe = bytes(mm[:n_b])
        bpt_by_domain[dom_label] = round(bpe.bytes_per_token(probe), 4)
        eval_bytes_measured[dom_label] = int(n_b)

    bpe.metadata["val_bytes_per_token"] = bpt_by_domain
    bpe.metadata["val_eval_bytes_measured"] = eval_bytes_measured
    out_path = out_dir / fname
    bpe.save(out_path)
    if alias_fname is not None:
        _link_or_copy(out_path, out_dir / alias_fname)

    t_load = time.perf_counter()
    reloaded = ByteLevelBPE.load(out_path)
    load_sec = time.perf_counter() - t_load
    if reloaded.vocab_size != vocab_sz:
        raise RuntimeError(f"Reloaded vocab mismatch for {fname}: {reloaded.vocab_size} != {vocab_sz}")

    entry: dict[str, Any] = {
        "vocab_size": bpe.vocab_size,
        "train_source": train_bin,
        "train_slice_bytes": len(train_slice),
        "train_slice_sha256": slice_sha,
        "fit_seconds": round(fit_sec, 3),
        "load_seconds": round(load_sec, 4),
        "sha256": _sha256_file(out_path),
        "val_bytes_per_token": bpt_by_domain,
        "val_eval_bytes_measured": eval_bytes_measured,
    }
    if alias_fname is not None:
        entry["alias_file"] = alias_fname
    print(
        f"[BPE] {fname}: V={bpe.vocab_size}, slice={len(train_slice):,} B, "
        f"fit={fit_sec:.2f}s, load={load_sec * 1e3:.1f}ms, B/tok={bpt_by_domain}",
        flush=True,
    )
    return fname, entry


def prepare_tokenizers(
    out_dir: Path,
    *,
    profile: str = "r104",
    workers: int = 1,
) -> dict[str, Any]:
    if profile == "r109_300m":
        specs: list[tuple[str, str, int, int, str | None]] = [
            ("bpe_v16384.json", "mixed_train.bin", 16384, 32_000_000, "bpe_mixed_v16384.json"),
            ("bpe_mixed_v8192.json", "mixed_train.bin", 8192, 16_000_000, None),
            ("bpe_mixed_v4096.json", "mixed_train.bin", 4096, 8_000_000, None),
            ("bpe_enwik8_v4096.json", "enwik8_train.bin", 4096, 8_000_000, None),
        ]
        eval_files = [
            ("mixed_val", "mixed_val.bin"),
            ("fineweb_val", "fineweb_val.bin"),
            ("code_val", "code_val.bin"),
            ("enwik8_val", "enwik8_val.bin"),
            ("enwik8_test", "enwik8_test.bin"),
        ]
        # Measure exact empirical B/tok across FULL held-out validation & test splits!
        eval_cap: int | None = None
    else:
        specs = [
            ("bpe_mixed_v4096.json", "mixed_train.bin", 4096, 6_000_000, None),
            ("bpe_mixed_v8192.json", "mixed_train.bin", 8192, 8_000_000, None),
            ("bpe_enwik8_v4096.json", "enwik8_train.bin", 4096, 6_000_000, None),
        ]
        eval_files = [
            ("fineweb_val", "fineweb_val.bin"),
            ("nemotron_code_val", "nemotron_code_val.bin"),
            ("enwik8_val", "enwik8_val.bin"),
            ("mixed_val", "mixed_val.bin"),
        ]
        eval_cap = 262_144

    jobs = [
        (str(out_dir), fname, train_bin, vocab_sz, slice_bytes, eval_files, eval_cap, alias_fname)
        for fname, train_bin, vocab_sz, slice_bytes, alias_fname in specs
    ]

    tok_manifest: dict[str, Any] = {}
    n_workers = max(1, min(int(workers), len(jobs)))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fit_one_tokenizer_worker, job) for job in jobs]
            results_map: dict[str, dict[str, Any]] = {}
            for fut in as_completed(futs):
                fname, entry = fut.result()
                results_map[fname] = entry
        for fname, *_ in specs:
            tok_manifest[fname] = results_map[fname]
    else:
        for job in jobs:
            fname, entry = _fit_one_tokenizer_worker(job)
            tok_manifest[fname] = entry

    return tok_manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Materialize multi-domain byte corpora & lossless ByteLevelBPE tokenizers"
    )
    ap.add_argument(
        "--profile",
        type=str,
        choices=("r109_300m", "r104"),
        default="r104",
        help="Corpus scale profile: 'r109_300m' (300 MB train, 6 MB val, V=16384 BPE) or 'r104'.",
    )
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--train-mb", type=int, default=None, help="Target MB for FineWeb & code train")
    ap.add_argument("--val-mb", type=int, default=None, help="Target MB for FineWeb & code val")
    ap.add_argument("--mixed-train-mb", type=int, default=None, help="Target MB for mixed_train")
    ap.add_argument("--mixed-val-mb", type=int, default=None, help="Target MB for mixed_val")
    ap.add_argument("--workers", type=int, default=1, help="CPU worker processes/threads (wrap >=8 in gpu_gate)")
    ap.add_argument("--only-nemotron", action="store_true", help="Internal flag: extract code only")
    ap.add_argument("--write-code-alias", action="store_true", help="Internal flag: hardlink code_*.bin")
    args = ap.parse_args(argv)

    is_300m = args.profile == "r109_300m"
    out_dir = Path(
        args.out_dir
        if args.out_dir is not None
        else (DEFAULT_CORPORA_300M_DIR if is_300m else DEFAULT_CORPORA_DIR)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mb = int(args.train_mb) if args.train_mb is not None else (125 if is_300m else 60)
    val_mb = int(args.val_mb) if args.val_mb is not None else 6
    mixed_train_mb = (
        int(args.mixed_train_mb) if args.mixed_train_mb is not None else (300 if is_300m else 100)
    )
    mixed_val_mb = (
        int(args.mixed_val_mb) if args.mixed_val_mb is not None else (6 if is_300m else 10)
    )
    workers = max(1, int(args.workers))

    train_b = train_mb * 1_000_000
    val_b = val_mb * 1_000_000

    if args.only_nemotron:
        prepare_nemotron_code(
            out_dir,
            train_target_bytes=train_b,
            val_target_bytes=val_b,
            workers=workers,
            write_code_alias=bool(args.write_code_alias or is_300m),
        )
        return 0

    t_all = time.perf_counter()
    # Stage 1: Materialize enwik8, FineWeb, and Nemotron Code (respecting total worker budget)
    enwik_res = prepare_enwik8(out_dir)
    fw_res = prepare_fineweb(
        out_dir, train_target_bytes=train_b, val_target_bytes=val_b, workers=workers
    )
    nem_res = prepare_nemotron_code(
        out_dir,
        train_target_bytes=train_b,
        val_target_bytes=val_b,
        workers=workers,
        write_code_alias=is_300m,
    )

    # Stage 2: Build balanced multi-domain mixed_train & mixed_val streams
    train_weights = (0.40, 0.40, 0.20)
    val_weights = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) if is_300m else (0.40, 0.40, 0.20)
    mixed_res = prepare_mixed(
        out_dir,
        train_target_bytes=mixed_train_mb * 1_000_000,
        val_target_bytes=mixed_val_mb * 1_000_000,
        train_weights=train_weights,
        val_weights=val_weights,
    )

    # Stage 3: Fit lossless ByteLevelBPE tokenizers in parallel on train-only slices
    tok_res = prepare_tokenizers(out_dir, profile=args.profile, workers=workers)

    manifest = {
        "schema_version": 1,
        "profile": args.profile,
        "corpora_dir": str(out_dir),
        "source_provenance": {
            "fineweb": {
                "dataset": "HuggingFaceFW/fineweb (FineWeb-10B local GPT-2 token shards)",
                "nature": "Web prose losslessly byte-decoded from GPT-2 token IDs",
                "shards": fw_res["source_shards"],
            },
            "code": {
                "dataset": "nvidia/Nemotron-Pretraining-Code-v2 (Synthetic-Code subset)",
                "nature": (
                    "LLM-rewritten, transpiled, QA, code-review, and student-teacher multi-language "
                    "code derived from open-source code seeds (synthetic-augmented pretraining code; "
                    "not unedited raw GitHub files)."
                ),
                "source_files": nem_res.get("source_files", {}),
                "smollm_python_edu_status": nem_res.get("smollm_python_edu_status", {}),
            },
            "enwik8": {
                "dataset": "Matt Mahoney canonical enwik8 (Wikipedia XML, 100,000,000 bytes)",
                "nature": "Canonical 90M train / 5M val / 5M test byte-level language modeling benchmark",
                "source_path": enwik_res["source_path"],
            },
        },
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
            "code_val": nem_res["samples"],
            "nemotron_code_val": nem_res["samples"],
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_meta = out_dir / ".nemotron_meta.json"
    if tmp_meta.exists():
        tmp_meta.unlink()

    print(f"\n[DONE] Wrote {manifest_path} in {time.perf_counter() - t_all:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
