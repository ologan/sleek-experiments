#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Populate persistent Modal Volume ``sleek-fineweb10b-gpt2`` on CPU ($0.00 GPU spend).

Caches and verifies the exact datasets for the matched GPT-2 124M 4,000-step
(2.10B-token) WSD parity run into Modal Volume ``sleek-fineweb10b-gpt2``
(mounted at ``/data`` inside Modal containers):

  1. ``kjj0/fineweb10B-gpt2`` (modded-nanogpt 256xint32 header, uint16 GPT-2 tokens):
       - ``/data/fineweb10b_gpt2/fineweb_val_000000.bin``
       - ``/data/fineweb10b_gpt2/fineweb_train_000001.bin`` .. ``fineweb_train_000021.bin``
  2. ``EleutherAI/lambada_openai`` (``default`` / ``test`` split, 5,153 items):
       - ``/data/eval/lambada_openai_test.jsonl``
       - ``/data/eval/lambada_openai_gpt2.json`` (pre-tokenized with ``tiktoken`` ``gpt2``)
  3. ``Salesforce/wikitext`` (``wikitext-103-raw-v1`` & ``wikitext-103-v1``, ``validation``):
       - ``/data/eval/wikitext103_raw_val.txt``
       - ``/data/eval/wikitext103_raw_val_gpt2.npy`` (``uint16``)
       - ``/data/eval/wikitext103_raw_val_ref_gpt2.npy`` (``uint16``, exact ``ref_bench`` ``"\\n\\n".join`` + ``allowed_special="all"``)
       - ``/data/eval/wikitext103_v1_val.txt``
       - ``/data/eval/wikitext103_v1_val_gpt2.npy`` (``uint16``)
  4. ``/data/manifest.json`` (also saved locally to ``results_fineweb10b_volume_manifest.json``).

Usage (CPU-only Modal container, gpu=None):
  /data/agent/sleek/venvs/sleek-remote/bin/modal run \\
      /data/agent/sleek/src/sleek-experiments/zipsr-adamw/cache_fineweb10b_modal.py
"""
from __future__ import annotations

import datetime as dt_mod
import hashlib
import json
import os
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "sleek-fineweb10b-gpt2"
VOLUME_MOUNT = "/data"
APP_NAME = "sleek-fineweb10b-gpt2-cacher"

FINEWEB_REPO = "kjj0/fineweb10B-gpt2"
FINEWEB_MAGIC = 20240520
FINEWEB_VERSION = 1
FINEWEB_HEADER_INTS = 256
FINEWEB_HEADER_BYTES = FINEWEB_HEADER_INTS * 4
FINEWEB_VAL_SHARD = "fineweb_val_000000.bin"
FINEWEB_TRAIN_SHARDS = [f"fineweb_train_{i:06d}.bin" for i in range(1, 22)]
FINEWEB_ALL_SHARDS = [FINEWEB_VAL_SHARD, *FINEWEB_TRAIN_SHARDS]

LAMBADA_REPO = "EleutherAI/lambada_openai"
LAMBADA_PARQUET_PATH = "default/test/default.parquet"
LAMBADA_JSONL_REPO_PATH = "data/lambada_test.jsonl"
LAMBADA_EXPECTED_ITEMS = 5153

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_CONFIGS: list[tuple[str, str, str]] = [
    ("wikitext-103-raw-v1", "wikitext-103-raw-v1/validation-00000-of-00001.parquet", "wikitext103_raw_val"),
    ("wikitext-103-v1", "wikitext-103-v1/validation-00000-of-00001.parquet", "wikitext103_v1_val"),
]

GPT2_MAX_TOKEN_ID = 50256  # <|endoftext|>, vocab size = 50257
MAX_WORKERS = 6

HERE = Path(__file__).resolve().parent
LOCAL_MANIFEST_PATH = HERE / "results_fineweb10b_volume_manifest.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.27,<2",
        "numpy>=2.0,<3",
        "pyarrow>=17.0",
        "tiktoken>=0.8",
    )
    .env(
        {
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _verify_fineweb_shard(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify modded-nanogpt 256xint32 header, exact file size, token bounds, and SHA256."""
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(f"Missing shard: {path}")

    size_bytes = path.stat().st_size
    if size_bytes < FINEWEB_HEADER_BYTES:
        raise ValueError(f"{path.name}: size {size_bytes} < header size {FINEWEB_HEADER_BYTES}")
    if expected_size is not None and size_bytes != expected_size:
        raise ValueError(f"{path.name}: size {size_bytes} != HF expected {expected_size}")

    h = hashlib.sha256()
    min_tok = 65535
    max_tok = 0

    with path.open("rb") as f:
        hdr_bytes = f.read(FINEWEB_HEADER_BYTES)
        if len(hdr_bytes) != FINEWEB_HEADER_BYTES:
            raise ValueError(f"{path.name}: truncated header ({len(hdr_bytes)} bytes)")
        h.update(hdr_bytes)
        hdr = struct.unpack(f"<{FINEWEB_HEADER_INTS}i", hdr_bytes)
        magic, version, num_tokens = int(hdr[0]), int(hdr[1]), int(hdr[2])

        if magic != FINEWEB_MAGIC:
            raise ValueError(f"{path.name}: bad magic {magic} (expected {FINEWEB_MAGIC})")
        if version != FINEWEB_VERSION:
            raise ValueError(f"{path.name}: bad version {version} (expected {FINEWEB_VERSION})")
        if num_tokens <= 0:
            raise ValueError(f"{path.name}: invalid num_tokens={num_tokens}")

        expected_from_hdr = FINEWEB_HEADER_BYTES + 2 * num_tokens
        if size_bytes != expected_from_hdr:
            raise ValueError(
                f"{path.name}: size {size_bytes} != header-implied {expected_from_hdr} "
                f"(num_tokens={num_tokens})"
            )

        # Stream remaining uint16 payload in 8 MiB chunks (multiple of 2 bytes)
        chunk_bytes = 8 * 1024 * 1024
        payload_read = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            if len(buf) % 2 != 0:
                raise ValueError(f"{path.name}: odd payload byte count")
            h.update(buf)
            payload_read += len(buf)
            arr = np.frombuffer(buf, dtype="<u2")
            c_min = int(arr.min())
            c_max = int(arr.max())
            min_tok = min(min_tok, c_min)
            max_tok = max(max_tok, c_max)

    if payload_read != 2 * num_tokens:
        raise ValueError(f"{path.name}: read {payload_read} payload bytes != {2 * num_tokens}")
    if max_tok > GPT2_MAX_TOKEN_ID:
        raise ValueError(f"{path.name}: max token {max_tok} exceeds GPT-2 max {GPT2_MAX_TOKEN_ID}")

    sha256 = h.hexdigest()
    lfs_match: bool | None = None
    if expected_sha256 is not None:
        lfs_match = sha256 == expected_sha256
        if not lfs_match:
            raise ValueError(f"{path.name}: SHA256 {sha256} != HF LFS SHA256 {expected_sha256}")

    return {
        "filename": path.name,
        "path": str(path),
        "split": "val" if path.name == FINEWEB_VAL_SHARD else "train",
        "size_bytes": size_bytes,
        "sha256": sha256,
        "hf_lfs_sha256_match": lfs_match,
        "header_magic": magic,
        "header_version": version,
        "num_tokens": num_tokens,
        "dtype": "uint16",
        "min_token": min_tok,
        "max_token": max_tok,
    }


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp_{dst.name}_{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_save_npy(dst: Path, arr: Any) -> None:
    import numpy as np

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp_{dst.name}_{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            np.save(f, arr)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def _cache_fineweb10b(
    out_dir: Path,
    *,
    force: bool,
    max_workers: int,
) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Verify exact filenames, sizes, and LFS SHA256 OIDs on HuggingFace first
    api = HfApi()
    repo_files: dict[str, dict[str, Any]] = {}
    for entry in api.list_repo_tree(FINEWEB_REPO, repo_type="dataset"):
        path_str = getattr(entry, "path", None)
        if not path_str:
            continue
        lfs = getattr(entry, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        repo_files[path_str] = {
            "size": getattr(entry, "size", None),
            "lfs_sha256": lfs_sha,
        }

    missing_remote = [f for f in FINEWEB_ALL_SHARDS if f not in repo_files]
    if missing_remote:
        raise FileNotFoundError(
            f"Missing expected shards in HF repo {FINEWEB_REPO}: {missing_remote}"
        )

    print(
        f"[fineweb10b] Verified all {len(FINEWEB_ALL_SHARDS)} shard filenames on HF "
        f"({FINEWEB_REPO}; repo has {len(repo_files)} entries)."
    )

    stage_root = Path("/tmp/hf_stage_fineweb10b")
    stage_root.mkdir(parents=True, exist_ok=True)

    def _process_one(fname: str) -> dict[str, Any]:
        dst = out_dir / fname
        meta = repo_files[fname]
        exp_size = meta["size"]
        exp_sha = meta["lfs_sha256"]

        # Idempotency check: skip download if already present and verified
        if not force and dst.is_file():
            try:
                info = _verify_fineweb_shard(
                    dst,
                    expected_size=exp_size,
                    expected_sha256=exp_sha,
                )
                info["skipped_download"] = True
                info["elapsed_s"] = 0.0
                return info
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[fineweb10b] Existing {fname} failed verification ({exc}); re-downloading...")

        t_shard = time.perf_counter()
        worker_stage = stage_root / fname.replace(".bin", "")
        worker_stage.mkdir(parents=True, exist_ok=True)
        tmp_dst = out_dir / f".tmp_{fname}"
        try:
            dl_path = Path(
                hf_hub_download(
                    repo_id=FINEWEB_REPO,
                    repo_type="dataset",
                    filename=fname,
                    local_dir=str(worker_stage),
                )
            )
            shutil.copyfile(dl_path, tmp_dst)
            info = _verify_fineweb_shard(
                tmp_dst,
                expected_size=exp_size,
                expected_sha256=exp_sha,
            )
            os.replace(tmp_dst, dst)
            info["filename"] = fname
            info["path"] = str(dst)
            info["split"] = "val" if fname == FINEWEB_VAL_SHARD else "train"
            info["skipped_download"] = False
            info["elapsed_s"] = round(time.perf_counter() - t_shard, 2)
            return info
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink()
            shutil.rmtree(worker_stage, ignore_errors=True)

    shard_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_one, f): f for f in FINEWEB_ALL_SHARDS}
        for done_count, fut in enumerate(as_completed(futs), start=1):
            fname = futs[fut]
            res = fut.result()
            shard_results[fname] = res
            action = "VERIFIED(cached)" if res["skipped_download"] else f"DOWNLOADED({res['elapsed_s']}s)"
            print(
                f"[fineweb10b] [{done_count:2d}/{len(FINEWEB_ALL_SHARDS)}] {fname}: "
                f"{action}, {res['num_tokens']:,} tokens, {res['size_bytes']:,} B, "
                f"sha256={res['sha256'][:16]}..."
            )

    shutil.rmtree(stage_root, ignore_errors=True)

    ordered_shards = [shard_results[f] for f in FINEWEB_ALL_SHARDS]
    val_shards = [s for s in ordered_shards if s["split"] == "val"]
    train_shards = [s for s in ordered_shards if s["split"] == "train"]

    return {
        "repo_id": FINEWEB_REPO,
        "header_format": "modded-nanogpt 256xint32 (magic=20240520, version=1, num_tokens=hdr[2]) + uint16 tokens",
        "num_shards_total": len(ordered_shards),
        "num_val_shards": len(val_shards),
        "num_train_shards": len(train_shards),
        "val_tokens": sum(s["num_tokens"] for s in val_shards),
        "train_tokens": sum(s["num_tokens"] for s in train_shards),
        "total_tokens": sum(s["num_tokens"] for s in ordered_shards),
        "total_bytes": sum(s["size_bytes"] for s in ordered_shards),
        "downloaded_count": sum(1 for s in ordered_shards if not s["skipped_download"]),
        "skipped_count": sum(1 for s in ordered_shards if s["skipped_download"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "shards": ordered_shards,
    }


def _cache_lambada_openai(eval_dir: Path, *, force: bool) -> dict[str, Any]:
    import pyarrow.parquet as pq
    import tiktoken
    from huggingface_hub import hf_hub_download

    eval_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dst = eval_dir / "lambada_openai_test.jsonl"
    json_dst = eval_dir / "lambada_openai_gpt2.json"

    t0 = time.perf_counter()
    skipped = False

    if not force and jsonl_dst.is_file() and json_dst.is_file():
        try:
            lines = jsonl_dst.read_text(encoding="utf-8").splitlines()
            parsed = json.loads(json_dst.read_text(encoding="utf-8"))
            items = parsed.get("items", [])
            if (
                len(lines) == LAMBADA_EXPECTED_ITEMS
                and parsed.get("num_items") == LAMBADA_EXPECTED_ITEMS
                and len(items) == LAMBADA_EXPECTED_ITEMS
                and all(
                    isinstance(it.get("context_tokens"), list)
                    and len(it["context_tokens"]) > 0
                    and isinstance(it.get("target_tokens"), list)
                    and len(it["target_tokens"]) > 0
                    and isinstance(it.get("full_tokens"), list)
                    and len(it["full_tokens"]) > 0
                    for it in items
                )
            ):
                skipped = True
                print(
                    f"[lambada_openai] VERIFIED(cached): {len(items)} items, "
                    f"total_full_tokens={parsed.get('total_full_tokens'):,}"
                )
                return {
                    "repo_id": LAMBADA_REPO,
                    "config": "default",
                    "split": "test",
                    "num_items": parsed["num_items"],
                    "concat_matches_full_count": parsed.get("concat_matches_full_count"),
                    "total_context_tokens": parsed.get("total_context_tokens"),
                    "total_target_tokens": parsed.get("total_target_tokens"),
                    "total_full_tokens": parsed.get("total_full_tokens"),
                    "max_full_tokens": parsed.get("max_full_tokens"),
                    "parquet_matches_repo_jsonl": parsed.get("parquet_matches_repo_jsonl"),
                    "jsonl_path": str(jsonl_dst),
                    "jsonl_size_bytes": jsonl_dst.stat().st_size,
                    "jsonl_sha256": _sha256_file(jsonl_dst),
                    "tokens_json_path": str(json_dst),
                    "tokens_json_size_bytes": json_dst.stat().st_size,
                    "tokens_json_sha256": _sha256_file(json_dst),
                    "skipped_download": True,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"[lambada_openai] Existing cached files failed verification ({exc}); rebuilding...")

    stage_dir = Path("/tmp/hf_stage_lambada")
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        parquet_path = Path(
            hf_hub_download(
                repo_id=LAMBADA_REPO,
                repo_type="dataset",
                filename=LAMBADA_PARQUET_PATH,
                local_dir=str(stage_dir),
            )
        )
        repo_jsonl_path = Path(
            hf_hub_download(
                repo_id=LAMBADA_REPO,
                repo_type="dataset",
                filename=LAMBADA_JSONL_REPO_PATH,
                local_dir=str(stage_dir),
            )
        )

        table = pq.read_table(parquet_path)
        if "text" not in table.column_names:
            raise ValueError(f"Expected 'text' column in {LAMBADA_PARQUET_PATH}, got {table.column_names}")
        texts: list[str] = table["text"].to_pylist()
        if len(texts) != LAMBADA_EXPECTED_ITEMS:
            raise ValueError(f"Expected {LAMBADA_EXPECTED_ITEMS} LAMBADA items, got {len(texts)}")

        # Cross-check against HF repo's raw data/lambada_test.jsonl
        repo_jsonl_texts = [
            json.loads(line)["text"]
            for line in repo_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        parquet_matches_repo_jsonl = texts == repo_jsonl_texts
        if not parquet_matches_repo_jsonl:
            print(
                f"[lambada_openai] NOTE: default.parquet ({len(texts)} items) differs from "
                f"data/lambada_test.jsonl ({len(repo_jsonl_texts)} items); using canonical default/test split."
            )

        # Save raw JSONL (canonical default/test split)
        jsonl_bytes = "".join(
            json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts
        ).encode("utf-8")
        _atomic_write_bytes(jsonl_dst, jsonl_bytes)

        # Pre-tokenize with tiktoken GPT-2 encoding (matches lm-evaluation-harness lambada_openai)
        enc = tiktoken.get_encoding("gpt2")
        items: list[dict[str, Any]] = []
        total_ctx = 0
        total_tgt = 0
        total_full = 0
        max_full = 0
        concat_matches = 0

        for idx, text in enumerate(texts):
            if " " not in text:
                raise ValueError(f"LAMBADA item {idx} contains no space separator: {text!r}")
            context_text, target_word = text.rsplit(" ", 1)
            if not target_word:
                raise ValueError(f"LAMBADA item {idx} has empty target word: {text!r}")
            target_text = " " + target_word

            ctx_toks = enc.encode(context_text, disallowed_special=())
            tgt_toks = enc.encode(target_text, disallowed_special=())
            full_toks = enc.encode(text, disallowed_special=())

            if not ctx_toks or not tgt_toks or not full_toks:
                raise ValueError(f"LAMBADA item {idx} tokenized to empty sequence")
            if max(max(ctx_toks), max(tgt_toks), max(full_toks)) > GPT2_MAX_TOKEN_ID:
                raise ValueError(f"LAMBADA item {idx} produced out-of-range GPT-2 token ID")

            if ctx_toks + tgt_toks == full_toks:
                concat_matches += 1

            total_ctx += len(ctx_toks)
            total_tgt += len(tgt_toks)
            total_full += len(full_toks)
            max_full = max(max_full, len(full_toks))

            items.append(
                {
                    "index": idx,
                    "context_tokens": ctx_toks,
                    "target_tokens": tgt_toks,
                    "full_tokens": full_toks,
                    "target_word": target_word,
                }
            )

        payload = {
            "dataset": LAMBADA_REPO,
            "config": "default",
            "split": "test",
            "tokenizer": "tiktoken:gpt2",
            "vocab_size": 50257,
            "eot_token_id": GPT2_MAX_TOKEN_ID,
            "split_rule": "context_text, target_word = text.rsplit(' ', 1); target_text = ' ' + target_word",
            "parquet_matches_repo_jsonl": parquet_matches_repo_jsonl,
            "num_items": len(items),
            "concat_matches_full_count": concat_matches,
            "total_context_tokens": total_ctx,
            "total_target_tokens": total_tgt,
            "total_full_tokens": total_full,
            "max_full_tokens": max_full,
            "items": items,
        }
        _atomic_write_bytes(
            json_dst,
            (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"),
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[lambada_openai] DOWNLOADED+TOKENIZED({elapsed_s}s): {len(items)} items, "
        f"ctx_toks={total_ctx:,}, tgt_toks={total_tgt:,}, full_toks={total_full:,}, "
        f"concat_eq_full={concat_matches}/{len(items)}, parquet_eq_jsonl={parquet_matches_repo_jsonl}"
    )
    return {
        "repo_id": LAMBADA_REPO,
        "config": "default",
        "split": "test",
        "num_items": len(items),
        "concat_matches_full_count": concat_matches,
        "total_context_tokens": total_ctx,
        "total_target_tokens": total_tgt,
        "total_full_tokens": total_full,
        "max_full_tokens": max_full,
        "parquet_matches_repo_jsonl": parquet_matches_repo_jsonl,
        "jsonl_path": str(jsonl_dst),
        "jsonl_size_bytes": jsonl_dst.stat().st_size,
        "jsonl_sha256": _sha256_file(jsonl_dst),
        "tokens_json_path": str(json_dst),
        "tokens_json_size_bytes": json_dst.stat().st_size,
        "tokens_json_sha256": _sha256_file(json_dst),
        "skipped_download": skipped,
        "elapsed_s": elapsed_s,
    }


def _cache_wikitext103(eval_dir: Path, *, force: bool) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import tiktoken
    from huggingface_hub import hf_hub_download

    eval_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    results: dict[str, Any] = {}

    for config_name, parquet_relpath, stem in WIKITEXT_CONFIGS:
        t0 = time.perf_counter()
        txt_dst = eval_dir / f"{stem}.txt"
        npy_dst = eval_dir / f"{stem}_gpt2.npy"

        if not force and txt_dst.is_file() and npy_dst.is_file():
            try:
                raw_text = txt_dst.read_text(encoding="utf-8")
                arr = np.load(npy_dst, allow_pickle=False)
                if (
                    len(raw_text) > 0
                    and arr.ndim == 1
                    and arr.dtype == np.uint16
                    and arr.size > 0
                    and int(arr.max()) <= GPT2_MAX_TOKEN_ID
                ):
                    num_rows = len(raw_text.splitlines())
                    print(
                        f"[{config_name}] VERIFIED(cached): {arr.size:,} uint16 tokens, "
                        f"{txt_dst.stat().st_size:,} B text"
                    )
                    results[config_name] = {
                        "repo_id": WIKITEXT_REPO,
                        "config": config_name,
                        "split": "validation",
                        "tokenizer": "tiktoken:gpt2",
                        "join_rule": "exact original wiki.valid reconstruction: ''.join(row if row else '\\n' for row in rows)",
                        "num_rows": num_rows,
                        "text_path": str(txt_dst),
                        "text_size_bytes": txt_dst.stat().st_size,
                        "text_sha256": _sha256_file(txt_dst),
                        "tokens_path": str(npy_dst),
                        "tokens_size_bytes": npy_dst.stat().st_size,
                        "tokens_sha256": _sha256_file(npy_dst),
                        "dtype": "uint16",
                        "num_tokens": int(arr.size),
                        "min_token": int(arr.min()),
                        "max_token": int(arr.max()),
                        "skipped_download": True,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    continue
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[{config_name}] Existing cached files failed verification ({exc}); rebuilding...")

        stage_dir = Path(f"/tmp/hf_stage_{stem}")
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            pq_path = Path(
                hf_hub_download(
                    repo_id=WIKITEXT_REPO,
                    repo_type="dataset",
                    filename=parquet_relpath,
                    local_dir=str(stage_dir),
                )
            )
            table = pq.read_table(pq_path)
            if "text" not in table.column_names:
                raise ValueError(f"Expected 'text' column in {parquet_relpath}, got {table.column_names}")
            rows: list[str] = table["text"].to_pylist()
            if not rows:
                raise ValueError(f"Empty validation split in {config_name}")

            # Reconstruct exact original Salesforce wiki.valid text line-for-line:
            # non-empty rows already end with '\n'; empty '' rows denote blank lines '\n'.
            parts: list[str] = []
            for r in rows:
                if not r:
                    parts.append("\n")
                elif r.endswith("\n"):
                    parts.append(r)
                else:
                    parts.append(r + "\n")
            full_text = "".join(parts)

            _atomic_write_bytes(txt_dst, full_text.encode("utf-8"))

            tokens = enc.encode(full_text, disallowed_special=())
            if not tokens:
                raise ValueError(f"{config_name} tokenized to 0 tokens")
            max_tok = max(tokens)
            if max_tok > GPT2_MAX_TOKEN_ID:
                raise ValueError(f"{config_name} max token {max_tok} > {GPT2_MAX_TOKEN_ID}")
            arr = np.asarray(tokens, dtype=np.uint16)
            _atomic_save_npy(npy_dst, arr)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

        elapsed_s = round(time.perf_counter() - t0, 2)
        print(
            f"[{config_name}] DOWNLOADED+TOKENIZED({elapsed_s}s): {len(rows):,} rows, "
            f"{arr.size:,} uint16 tokens, {txt_dst.stat().st_size:,} B text, {npy_dst.stat().st_size:,} B npy"
        )
        results[config_name] = {
            "repo_id": WIKITEXT_REPO,
            "config": config_name,
            "split": "validation",
            "tokenizer": "tiktoken:gpt2",
            "join_rule": "exact original wiki.valid reconstruction: ''.join(row if row else '\\n' for row in rows)",
            "num_rows": len(rows),
            "text_path": str(txt_dst),
            "text_size_bytes": txt_dst.stat().st_size,
            "text_sha256": _sha256_file(txt_dst),
            "tokens_path": str(npy_dst),
            "tokens_size_bytes": npy_dst.stat().st_size,
            "tokens_sha256": _sha256_file(npy_dst),
            "dtype": "uint16",
            "num_tokens": int(arr.size),
            "min_token": int(arr.min()),
            "max_token": int(arr.max()),
            "skipped_download": False,
            "elapsed_s": elapsed_s,
        }

    # Also generate & verify exact ref_bench WikiText-103 tokenization (keeps legacy files untouched):
    # Matches ref_bench_gpt2_124m_wsd_4k.py:497-505 bit-for-bit:
    #   full_text = "\n\n".join(str(r["text"]) for r in ds if str(r["text"]).strip())
    #   toks = enc.encode(full_text, allowed_special="all")
    t_ref0 = time.perf_counter()
    ref_config = "wikitext-103-raw-v1"
    ref_parquet = "wikitext-103-raw-v1/validation-00000-of-00001.parquet"
    ref_npy_dst = eval_dir / "wikitext103_raw_val_ref_gpt2.npy"
    ref_info: dict[str, Any] | None = None

    if not force and ref_npy_dst.is_file():
        try:
            arr_ref = np.load(ref_npy_dst, allow_pickle=False)
            if (
                arr_ref.ndim == 1
                and arr_ref.dtype == np.uint16
                and arr_ref.size > 0
                and int(arr_ref.max()) <= GPT2_MAX_TOKEN_ID
            ):
                print(
                    f"[{ref_config}:ref_bench] VERIFIED(cached): {arr_ref.size:,} uint16 tokens "
                    f"({ref_npy_dst.stat().st_size:,} B npy)"
                )
                ref_info = {
                    "repo_id": WIKITEXT_REPO,
                    "config": ref_config,
                    "split": "validation",
                    "variant": "ref_bench",
                    "tokenizer": "tiktoken:gpt2 (allowed_special='all')",
                    "join_rule": "'\\n\\n'.join(str(r['text']) for r in ds if str(r['text']).strip())",
                    "tokens_path": str(ref_npy_dst),
                    "tokens_size_bytes": ref_npy_dst.stat().st_size,
                    "tokens_sha256": _sha256_file(ref_npy_dst),
                    "dtype": "uint16",
                    "num_tokens": int(arr_ref.size),
                    "min_token": int(arr_ref.min()),
                    "max_token": int(arr_ref.max()),
                    "skipped_download": True,
                    "elapsed_s": round(time.perf_counter() - t_ref0, 2),
                }
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[{ref_config}:ref_bench] Existing cached file failed verification ({exc}); rebuilding...")

    if ref_info is None:
        stage_ref = Path("/tmp/hf_stage_wikitext103_raw_val_ref")
        stage_ref.mkdir(parents=True, exist_ok=True)
        try:
            pq_path = Path(
                hf_hub_download(
                    repo_id=WIKITEXT_REPO,
                    repo_type="dataset",
                    filename=ref_parquet,
                    local_dir=str(stage_ref),
                )
            )
            table = pq.read_table(pq_path)
            if "text" not in table.column_names:
                raise ValueError(f"Expected 'text' column in {ref_parquet}, got {table.column_names}")
            rows_raw: list[str] = table["text"].to_pylist()
            if not rows_raw:
                raise ValueError(f"Empty validation split in {ref_config}")
            nonempty_rows = [str(r) for r in rows_raw if str(r).strip()]
            full_text_ref = "\n\n".join(nonempty_rows)
            tokens_ref = enc.encode(full_text_ref, allowed_special="all")
            if not tokens_ref:
                raise ValueError(f"{ref_config}:ref_bench tokenized to 0 tokens")
            max_tok_ref = max(tokens_ref)
            if max_tok_ref > GPT2_MAX_TOKEN_ID:
                raise ValueError(f"{ref_config}:ref_bench max token {max_tok_ref} > {GPT2_MAX_TOKEN_ID}")
            arr_ref = np.asarray(tokens_ref, dtype=np.uint16)
            _atomic_save_npy(ref_npy_dst, arr_ref)
            # Round-trip verify written file
            arr_check = np.load(ref_npy_dst, allow_pickle=False)
            if not np.array_equal(arr_check, arr_ref):
                raise ValueError(f"{ref_npy_dst} round-trip verification failed")
        finally:
            shutil.rmtree(stage_ref, ignore_errors=True)

        elapsed_ref = round(time.perf_counter() - t_ref0, 2)
        ref_sha = _sha256_file(ref_npy_dst)
        print(
            f"[{ref_config}:ref_bench] DOWNLOADED+TOKENIZED({elapsed_ref}s): "
            f"{len(nonempty_rows):,}/{len(rows_raw):,} non-empty rows, "
            f"{arr_ref.size:,} uint16 tokens, {ref_npy_dst.stat().st_size:,} B npy, sha256={ref_sha[:16]}..."
        )
        ref_info = {
            "repo_id": WIKITEXT_REPO,
            "config": ref_config,
            "split": "validation",
            "variant": "ref_bench",
            "tokenizer": "tiktoken:gpt2 (allowed_special='all')",
            "join_rule": "'\\n\\n'.join(str(r['text']) for r in ds if str(r['text']).strip())",
            "num_rows_total": len(rows_raw),
            "num_rows_nonempty": len(nonempty_rows),
            "tokens_path": str(ref_npy_dst),
            "tokens_size_bytes": ref_npy_dst.stat().st_size,
            "tokens_sha256": ref_sha,
            "dtype": "uint16",
            "num_tokens": int(arr_ref.size),
            "min_token": int(arr_ref.min()),
            "max_token": int(arr_ref.max()),
            "skipped_download": False,
            "elapsed_s": elapsed_ref,
        }

    results["wikitext-103-raw-v1-ref"] = ref_info
    return results


@app.function(
    gpu=None,
    cpu=4.0,
    memory=8192,
    timeout=900,
    max_containers=1,
    image=image,
    volumes={VOLUME_MOUNT: vol},
)
def populate_volume(force: bool = False, max_workers: int = MAX_WORKERS) -> dict[str, Any]:
    """CPU-only Modal worker that populates & verifies /data in sleek-fineweb10b-gpt2."""
    t_start = time.perf_counter()
    vol.reload()

    root = Path(VOLUME_MOUNT)
    fineweb_dir = root / "fineweb10b_gpt2"
    eval_dir = root / "eval"
    manifest_path = root / "manifest.json"

    print(
        f"[modal-cpu] Populating volume={VOLUME_NAME!r} at {VOLUME_MOUNT} "
        f"(gpu=None, cpu=4.0, mem=8192MiB, force={force}, workers={max_workers})"
    )

    fineweb_info = _cache_fineweb10b(fineweb_dir, force=force, max_workers=max_workers)
    lambada_info = _cache_lambada_openai(eval_dir, force=force)
    wikitext_info = _cache_wikitext103(eval_dir, force=force)

    # Compute total volume size across all managed data files (excluding manifest.json itself)
    eval_bytes = (
        lambada_info["jsonl_size_bytes"]
        + lambada_info["tokens_json_size_bytes"]
        + sum(
            w.get("text_size_bytes", 0) + w["tokens_size_bytes"]
            for w in wikitext_info.values()
        )
    )
    total_data_bytes = fineweb_info["total_bytes"] + eval_bytes

    t_before_commit = time.perf_counter()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": dt_mod.datetime.now(dt_mod.UTC).isoformat(timespec="seconds"),
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "modal_compute": {"gpu": None, "cpu": 4.0, "memory_mib": 8192, "gpu_spend_usd": 0.0},
        "summary": {
            "total_data_bytes": total_data_bytes,
            "total_data_gb_decimal": round(total_data_bytes / 1e9, 4),
            "total_data_gib_binary": round(total_data_bytes / (1024**3), 4),
            "fineweb_num_shards_total": fineweb_info["num_shards_total"],
            "fineweb_num_val_shards": fineweb_info["num_val_shards"],
            "fineweb_num_train_shards": fineweb_info["num_train_shards"],
            "fineweb_val_tokens": fineweb_info["val_tokens"],
            "fineweb_train_tokens": fineweb_info["train_tokens"],
            "fineweb_total_tokens": fineweb_info["total_tokens"],
            "lambada_openai_num_items": lambada_info["num_items"],
            "lambada_openai_full_tokens": lambada_info["total_full_tokens"],
            "wikitext103_raw_val_tokens": wikitext_info["wikitext-103-raw-v1"]["num_tokens"],
            "wikitext103_raw_val_ref_tokens": wikitext_info["wikitext-103-raw-v1-ref"]["num_tokens"],
            "wikitext103_raw_val_ref_sha256": wikitext_info["wikitext-103-raw-v1-ref"]["tokens_sha256"],
            "wikitext103_v1_val_tokens": wikitext_info["wikitext-103-v1"]["num_tokens"],
            "container_work_wall_s": round(t_before_commit - t_start, 2),
        },
        "datasets": {
            "fineweb10b_gpt2": fineweb_info,
            "lambada_openai": lambada_info,
            "wikitext103": wikitext_info,
        },
        "files": {
            "fineweb_val": str(fineweb_dir / FINEWEB_VAL_SHARD),
            "fineweb_train_first": str(fineweb_dir / FINEWEB_TRAIN_SHARDS[0]),
            "fineweb_train_last": str(fineweb_dir / FINEWEB_TRAIN_SHARDS[-1]),
            "lambada_openai_test_jsonl": lambada_info["jsonl_path"],
            "lambada_openai_gpt2_json": lambada_info["tokens_json_path"],
            "wikitext103_raw_val_txt": wikitext_info["wikitext-103-raw-v1"]["text_path"],
            "wikitext103_raw_val_gpt2_npy": wikitext_info["wikitext-103-raw-v1"]["tokens_path"],
            "wikitext103_raw_val_ref_gpt2_npy": wikitext_info["wikitext-103-raw-v1-ref"]["tokens_path"],
            "wikitext103_v1_val_txt": wikitext_info["wikitext-103-v1"]["text_path"],
            "wikitext103_v1_val_gpt2_npy": wikitext_info["wikitext-103-v1"]["tokens_path"],
            "manifest_json": str(manifest_path),
        },
    }

    _atomic_write_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
    )

    t_commit0 = time.perf_counter()
    vol.commit()
    commit_s = round(time.perf_counter() - t_commit0, 2)
    container_total_s = round(time.perf_counter() - t_start, 2)

    # Record commit + total container wall time and do a tiny final commit for manifest.json
    manifest["summary"]["volume_commit_s"] = commit_s
    manifest["summary"]["container_total_wall_s"] = container_total_s
    _atomic_write_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
    )
    vol.commit()

    manifest["summary"]["container_total_wall_s"] = round(time.perf_counter() - t_start, 2)
    print(
        f"[modal-cpu] DONE: {manifest['summary']['total_data_gb_decimal']:.4f} GB "
        f"({manifest['summary']['total_data_gib_binary']:.4f} GiB) cached to volume {VOLUME_NAME!r} "
        f"in {manifest['summary']['container_total_wall_s']:.2f}s (commit={commit_s:.2f}s, GPU spend=$0.00)."
    )
    return manifest


@app.local_entrypoint()
def main(force: bool = False, max_workers: int = MAX_WORKERS) -> None:
    t0 = time.perf_counter()
    manifest = populate_volume.remote(force=force, max_workers=max_workers)
    local_wall_s = round(time.perf_counter() - t0, 2)
    manifest["summary"]["local_end_to_end_wall_s"] = local_wall_s

    LOCAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    s = manifest["summary"]
    print("\n=== sleek-fineweb10b-gpt2 Volume Cache Summary ===")
    print(f"  Volume name:             {manifest['volume_name']} (mount: {manifest['volume_mount']})")
    print(f"  Total data cached:       {s['total_data_gb_decimal']:.4f} GB ({s['total_data_gib_binary']:.4f} GiB, {s['total_data_bytes']:,} bytes)")
    print(f"  FineWeb-10B shards:      {s['fineweb_num_shards_total']} total ({s['fineweb_num_val_shards']} val + {s['fineweb_num_train_shards']} train)")
    print(f"  FineWeb-10B tokens:      {s['fineweb_total_tokens']:,} total ({s['fineweb_val_tokens']:,} val + {s['fineweb_train_tokens']:,} train)")
    print(f"  LAMBADA OpenAI items:    {s['lambada_openai_num_items']:,} ({s['lambada_openai_full_tokens']:,} GPT-2 tokens)")
    print(f"  WikiText-103 raw val:    {s['wikitext103_raw_val_tokens']:,} GPT-2 uint16 tokens")
    print(f"  WikiText-103 raw ref:    {s['wikitext103_raw_val_ref_tokens']:,} GPT-2 uint16 tokens (sha256={s['wikitext103_raw_val_ref_sha256'][:16]}...)")
    print(f"  WikiText-103 v1 val:     {s['wikitext103_v1_val_tokens']:,} GPT-2 uint16 tokens")
    print(f"  Container wall time:     {s['container_total_wall_s']:.2f}s (local end-to-end: {local_wall_s:.2f}s)")
    print("  Modal GPU spend:         $0.00 (gpu=None)")
    print(f"  Local manifest saved ->  {LOCAL_MANIFEST_PATH}")
