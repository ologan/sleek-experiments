# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 104 Multi-Domain Real-Byte Data Pipeline, Pure-Python BPE & Perturbation Engine.

100% PyTorch-free, zero private ``sleek._*`` imports, and zero external runtime
dependencies (Python standard library + ``numpy`` only).

Provides:
  1. ``ByteLevelBPE`` — Fast deterministic lossless byte-level BPE tokenizer with
     indexed-heap greedy training and LRU-cached regex pre-tokenized encoding.
  2. Exact Cartesia normalized Bits-Per-Byte (BPB) math for byte and BPE models.
  3. Zero-copy ``np.memmap`` corpus loader (``enwik8``, ``fineweb``, ``nemotron_code``,
     ``mixed``, ``algorithmic``, plus ``tiny_ci`` fallback for unit tests).
  4. Packed multi-document batch sampler emitting ``(input_ids, targets, doc_id, pos_ids)``
     with zero cross-document target leakage and exact paired byte/BPE validation spans.
  5. Cartesia Part 2 Perturbation Engine operating on REAL held-out validation bytes
     across ``clean``, ``typos_10pct``, ``casing_spongebob``, ``whitespace_indent``,
     and ``multilingual_utf8`` (real non-ASCII Wikipedia spans from ``enwik8_val``).
"""

from __future__ import annotations

import heapq
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_CORPORA_300M_DIR",
    "DEFAULT_CORPORA_DIR",
    "DEFAULT_MAX_EVAL_BYTES_BY_CORPUS",
    "IGNORE_INDEX",
    "LN2",
    "PERTURBATION_REGIMES",
    "ByteLevelBPE",
    "CorpusSplit",
    "PackedBatch",
    "PackedBatchSampler",
    "build_cartesia_perturbation_suite",
    "build_corpus_eval_batches",
    "build_paired_eval_batches",
    "build_perturbation_eval_batches",
    "compute_bpb",
    "compute_bpe_bpb",
    "compute_byte_bpb",
    "default_max_eval_bytes",
    "extract_enwik8_multilingual_docs",
    "load_bpe_tokenizer",
    "load_corpus_split",
    "measure_bpe_fragmentation",
    "pack_documents_to_batches",
    "perturb_casing_spongebob",
    "perturb_typos_10pct",
    "perturb_whitespace_indent",
]

DEFAULT_CORPORA_DIR: Path = Path("/data/agent/sleek/dl/r104_corpora")
DEFAULT_CORPORA_300M_DIR: Path = Path("/data/agent/sleek/dl/r109_corpora_300m")
DEFAULT_MAX_EVAL_BYTES_BY_CORPUS: dict[str, int | None] = {
    "enwik8": 5_000_000,
    "mixed": 1_048_576,
    "fineweb": 1_048_576,
    "code": 1_048_576,
    "nemotron_code": 1_048_576,
    "tiny_ci": None,
}
IGNORE_INDEX: int = -100
LN2: float = math.log(2.0)


def default_max_eval_bytes(corpus: str, split: str = "val") -> int | None:
    """Return recommended evaluation byte budget for ``corpus`` (full 5 MB for ``enwik8``,
    1 MiB for mixed/domain corpora, full split ``None`` for ``tiny_ci``)."""
    _ = split
    return DEFAULT_MAX_EVAL_BYTES_BY_CORPUS.get(str(corpus).strip().lower(), 1_048_576)

PERTURBATION_REGIMES: tuple[str, ...] = (
    "clean",
    "typos_10pct",
    "casing_spongebob",
    "whitespace_indent",
    "multilingual_utf8",
)

# Lossless byte-level pre-tokenizer regex:
# - Separates contractions, ASCII words (with optional single leading space),
#   1-3 digit number runs (authentic Llama-3/SmolLM3 digit chunking), punctuation runs,
#   multi-byte UTF-8 runs, newlines, horizontal whitespace runs, and a final single-byte
#   catch-all so ``b"".join(pattern.findall(raw)) == raw`` for EVERY arbitrary ``bytes``.
DEFAULT_PRETOK_PATTERN: bytes = (
    rb"'(?:[sdmt]|ll|ve|re)"
    rb"| ?[A-Za-z]{1,64}"
    rb"| ?[0-9]{1,3}"
    rb"| ?[^\sA-Za-z0-9\x80-\xff]{1,8}"
    rb"|[\x80-\xff]{1,16}"
    rb"|\r?\n"
    rb"|[ \t]{1,16}"
    rb"|[\s\S]"
)

_TOKENIZER_ALIASES: dict[str, str] = {
    "mixed_v4096": "bpe_mixed_v4096.json",
    "mixed_v8192": "bpe_mixed_v8192.json",
    "mixed_v16384": "bpe_v16384.json",
    "v16384": "bpe_v16384.json",
    "enwik8_v4096": "bpe_enwik8_v4096.json",
}

_TINY_CI_DOCS: tuple[bytes, ...] = (
    (
        b"Hierarchical byte networks replace rigid subword tokenizers with end-to-end "
        b"learned dynamic chunking directly over raw UTF-8 byte streams. Coarse attention "
        b"blocks focus compute on high-entropy semantic boundaries while outer recurrent "
        b"layers process local structure in linear time.\n"
    ),
    (
        b"def dynamic_chunk(hidden, boundary_probs, target_ratio=6.0):\n"
        b"    flags = [1 if (i == 0 or p >= 0.5) else 0 for i, p in enumerate(boundary_probs)]\n"
        b"    kept = [h for h, f in zip(hidden, flags) if f == 1]\n"
        b"    return kept, sum(flags) / max(1, len(flags))\n"
    ),
    (
        "<page>\n"
        "  <title>Blackwell Byte Modeling</title>\n"
        "  <text>Français: réseaux hiérarchiques (éèêë); Русский: иерархические сети; "
        "日本語: 動的チャンク分割; Ελληνικά: ∀x ∈ ℝ, Σ p·log₂(1/p); العربية: الشبكات العصبية.</text>\n"
        "</page>\n"
    ).encode(),
    (
        b"for step in range(16):\n"
        b"    loss_nats = cross_entropy(logits, targets)\n"
        b"    bpb = loss_nats / 0.6931471805599453\n"
        b"    if step % 4 == 0:\n"
        b"        print(f'step={step} bpb={bpb:.4f}')\n"
    ),
)


def _load_sibling_module(mod_name: str) -> ModuleType:
    this_dir = Path(__file__).resolve().parent
    path = this_dir / f"{mod_name}.py"
    ns_key = f"looped_hnet_smol.{mod_name}"
    cached = sys.modules.get(ns_key)
    if cached is not None:
        return cached
    existing = sys.modules.get(mod_name)
    existing_file = getattr(existing, "__file__", None) if existing is not None else None
    if existing is not None and existing_file and Path(existing_file).resolve() == path:
        sys.modules[ns_key] = existing
        return existing
    spec = importlib.util.spec_from_file_location(ns_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Exact Cartesia Normalized Bits-Per-Byte (BPB) Math
# ---------------------------------------------------------------------------


def compute_byte_bpb(mean_byte_nll: float) -> float:
    """Compute exact Bits-Per-Byte for a byte-level model from mean NLL in nats."""
    return float(mean_byte_nll) / LN2


def compute_bpe_bpb(
    mean_token_nll: float,
    n_valid_tokens: int,
    n_raw_bytes: int,
) -> float:
    """Compute exact Cartesia normalized Bits-Per-Byte for a BPE model.

    ``BPB_BPE = (mean_token_nll * N_valid_tokens) / (N_raw_bytes * ln(2))``
    """
    if int(n_raw_bytes) <= 0:
        raise ValueError(f"n_raw_bytes must be > 0, got {n_raw_bytes}")
    if int(n_valid_tokens) < 0:
        raise ValueError(f"n_valid_tokens must be >= 0, got {n_valid_tokens}")
    return (float(mean_token_nll) * float(n_valid_tokens)) / (float(n_raw_bytes) * LN2)


def compute_bpb(
    mean_nll: float,
    *,
    n_valid_tokens: int,
    n_raw_bytes: int,
) -> float:
    """Unified exact BPB helper (reduces to ``mean_nll / ln(2)`` when ``n_valid_tokens == n_raw_bytes``)."""
    return compute_bpe_bpb(mean_nll, n_valid_tokens=n_valid_tokens, n_raw_bytes=n_raw_bytes)


# ---------------------------------------------------------------------------
# Fast Deterministic Pure-Python Byte-Level BPE Tokenizer
# ---------------------------------------------------------------------------


class ByteLevelBPE:
    """Lossless deterministic pure-Python byte-level BPE tokenizer (``[0..255]`` + merges).

    Uses lossless regex pre-tokenization + indexed-heap greedy pair counting during
    training and a bounded chunk cache during encoding so fitting ``V=4096`` / ``V=8192``
    runs in seconds and encoding 60 MB runs in a few seconds in pure Python.
    """

    def __init__(
        self,
        merges: Sequence[tuple[int, int]] = (),
        *,
        pretok_pattern: bytes = DEFAULT_PRETOK_PATTERN,
        metadata: dict[str, Any] | None = None,
        cache_limit: int = 131_072,
    ) -> None:
        self.merges: tuple[tuple[int, int], ...] = tuple((int(a), int(b)) for a, b in merges)
        self.pretok_pattern: bytes = bytes(pretok_pattern)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._pretok_re: re.Pattern[bytes] = re.compile(self.pretok_pattern)
        self._merge_rank: dict[tuple[int, int], int] = {
            pair: idx for idx, pair in enumerate(self.merges)
        }
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
        self._token_byte_lens: np.ndarray = np.asarray(
            [len(b) for b in self._id_to_bytes], dtype=np.int32
        )
        self._cache_limit: int = int(cache_limit)
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    def token_bytes(self, token_id: int) -> bytes:
        return self._id_to_bytes[int(token_id)]

    def token_byte_lengths(self, token_ids: np.ndarray | Sequence[int]) -> np.ndarray:
        """Vectorized byte lengths for an array of token IDs."""
        arr = np.asarray(token_ids, dtype=np.int32)
        return self._token_byte_lens[arr]

    @classmethod
    def train(
        cls,
        corpus: str | bytes | bytearray | memoryview | np.ndarray | Sequence[str | bytes],
        *,
        vocab_size: int = 4096,
        min_freq: int = 2,
        max_train_bytes: int | None = None,
        pretok_pattern: bytes = DEFAULT_PRETOK_PATTERN,
        metadata: dict[str, Any] | None = None,
    ) -> ByteLevelBPE:
        """Fit deterministic byte-level BPE merges via indexed-heap pair counting."""
        target_v = int(vocab_size)
        if target_v < 256:
            raise ValueError(f"ByteLevelBPE vocab_size must be >= 256, got {target_v}")
        min_f = max(1, int(min_freq))
        pat = re.compile(bytes(pretok_pattern))

        # 1. Pre-tokenize corpus into frequency-weighted unique byte chunks
        chunk_freqs: Counter[bytes] = Counter()
        consumed = 0
        cap = int(max_train_bytes) if max_train_bytes is not None else None

        def _feed_raw(raw: bytes) -> bool:
            nonlocal consumed
            if not raw:
                return False
            if cap is not None:
                rem = cap - consumed
                if rem <= 0:
                    return True
                if len(raw) > rem:
                    raw = raw[:rem]
            chunk_freqs.update(pat.findall(raw))
            consumed += len(raw)
            return cap is not None and consumed >= cap

        if isinstance(corpus, str):
            _feed_raw(corpus.encode("utf-8"))
        elif isinstance(corpus, (bytes, bytearray, memoryview)):
            _feed_raw(bytes(corpus))
        elif isinstance(corpus, np.ndarray):
            _feed_raw(np.asarray(corpus, dtype=np.uint8).tobytes())
        else:
            for item in corpus:
                raw_item = (
                    item.encode("utf-8")
                    if isinstance(item, str)
                    else (
                        np.asarray(item, dtype=np.uint8).tobytes()
                        if isinstance(item, np.ndarray)
                        else bytes(item)
                    )
                )
                if _feed_raw(raw_item):
                    break

        # 2. Build indexed word table, pair counts, and inverted index pair -> word IDs
        words: list[list[int]] = []
        freqs: list[int] = []
        pair_counts: dict[tuple[int, int], int] = {}
        pair_to_words: dict[tuple[int, int], set[int]] = {}

        for chunk, freq in chunk_freqs.items():
            if len(chunk) < 2:
                continue
            wid = len(words)
            seq = list(chunk)
            words.append(seq)
            freqs.append(freq)
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                s = pair_to_words.get(pair)
                if s is None:
                    pair_to_words[pair] = {wid}
                else:
                    s.add(wid)

        # Min-heap on (-freq, (a, b)) gives deterministic highest-freq, smallest-tuple tiebreak
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_f
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        next_id = 256

        while next_id < target_v and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(best_pair, 0)
            if cur_cnt != -neg_cnt or cur_cnt < min_f:
                continue

            merges.append(best_pair)
            a_t, b_t = best_pair
            new_id = next_id
            next_id += 1

            affected = pair_to_words.pop(best_pair, None)
            pair_counts[best_pair] = 0
            if not affected:
                continue

            dirty_pairs: set[tuple[int, int]] = set()

            for wid in affected:
                seq = words[wid]
                n = len(seq)
                if n < 2:
                    continue

                # Merge non-overlapping left-to-right occurrences of (a_t, b_t)
                new_seq: list[int] = []
                i = 0
                changed = False
                while i < n:
                    if i + 1 < n and seq[i] == a_t and seq[i + 1] == b_t:
                        new_seq.append(new_id)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if not changed:
                    continue

                freq = freqs[wid]
                old_pair_set: set[tuple[int, int]] = set()
                for j in range(n - 1):
                    p = (seq[j], seq[j + 1])
                    old_pair_set.add(p)
                    if p != best_pair:
                        new_c = pair_counts.get(p, 0) - freq
                        pair_counts[p] = new_c
                        dirty_pairs.add(p)

                new_pair_set: set[tuple[int, int]] = set()
                m = len(new_seq)
                for j in range(m - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    new_pair_set.add(p)
                    pair_counts[p] = pair_counts.get(p, 0) + freq
                    dirty_pairs.add(p)

                for p in old_pair_set - new_pair_set:
                    if p != best_pair:
                        wset = pair_to_words.get(p)
                        if wset is not None:
                            wset.discard(wid)

                for p in new_pair_set - old_pair_set:
                    wset = pair_to_words.get(p)
                    if wset is None:
                        pair_to_words[p] = {wid}
                    else:
                        wset.add(wid)

                words[wid] = new_seq

            for p in dirty_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_f:
                    heapq.heappush(heap, (-cnt, p))

        meta = dict(metadata or {})
        meta.setdefault("train_bytes_consumed", consumed)
        meta.setdefault("unique_pretok_chunks", len(chunk_freqs))
        return cls(merges, pretok_pattern=pretok_pattern, metadata=meta)

    def _encode_chunk_uncached(self, chunk: bytes) -> tuple[int, ...]:
        n = len(chunk)
        if n <= 1 or not self._merge_rank:
            return tuple(chunk)
        ids = list(chunk)
        merge_rank = self._merge_rank
        num_merges = len(self.merges)
        while len(ids) >= 2:
            best_rank = num_merges
            best_pair: tuple[int, int] | None = None
            prev = ids[0]
            for nxt in ids[1:]:
                pair = (prev, nxt)
                rk = merge_rank.get(pair)
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = pair
                prev = nxt
            if best_pair is None:
                break
            a_t, b_t = best_pair
            new_id = 256 + best_rank
            out: list[int] = []
            i = 0
            m = len(ids)
            while i < m:
                if i + 1 < m and ids[i] == a_t and ids[i + 1] == b_t:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return tuple(ids)

    def encode_chunk(self, chunk: bytes) -> tuple[int, ...]:
        res = self._encode_cache.get(chunk)
        if res is not None:
            return res
        res = self._encode_chunk_uncached(chunk)
        if len(self._encode_cache) < self._cache_limit:
            self._encode_cache[chunk] = res
        return res

    def encode(self, data: str | bytes | bytearray | memoryview | np.ndarray) -> list[int]:
        """Encode text or raw bytes losslessly into BPE token IDs."""
        if isinstance(data, str):
            raw = data.encode("utf-8")
        elif isinstance(data, np.ndarray):
            raw = np.asarray(data, dtype=np.uint8).tobytes()
        elif isinstance(data, bytes):
            raw = data
        else:
            raw = bytes(data)
        if not raw:
            return []
        chunks = self._pretok_re.findall(raw)
        cache = self._encode_cache
        cache_limit = self._cache_limit
        encode_uncached = self._encode_chunk_uncached
        out: list[int] = []
        extend = out.extend
        for ch in chunks:
            toks = cache.get(ch)
            if toks is None:
                toks = encode_uncached(ch)
                if len(cache) < cache_limit:
                    cache[ch] = toks
            extend(toks)
        return out

    def encode_array(self, data: str | bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
        """Encode text or raw bytes into an ``int32`` NumPy array."""
        return np.asarray(self.encode(data), dtype=np.int32)

    def decode(self, token_ids: Sequence[int] | np.ndarray) -> bytes:
        """Exact lossless decode of BPE token IDs back to raw ``bytes``."""
        id_to_b = self._id_to_bytes
        return b"".join(id_to_b[int(tid)] for tid in token_ids)

    def bytes_per_token(self, data: str | bytes | np.ndarray) -> float:
        if isinstance(data, str):
            raw = data.encode("utf-8")
        elif isinstance(data, np.ndarray):
            raw = np.asarray(data, dtype=np.uint8).tobytes()
        else:
            raw = bytes(data)
        toks = self.encode(raw)
        return float(len(raw)) / float(max(1, len(toks)))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "vocab_size": self.vocab_size,
            "pretok_pattern_latin1": self.pretok_pattern.decode("latin-1"),
            "merges": [[a, b] for a, b in self.merges],
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteLevelBPE:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        pat = payload.get("pretok_pattern_latin1")
        pretok = pat.encode("latin-1") if pat is not None else DEFAULT_PRETOK_PATTERN
        merges = [(int(pair[0]), int(pair[1])) for pair in payload["merges"]]
        return cls(
            merges=merges,
            pretok_pattern=pretok,
            metadata=payload.get("metadata", {}),
        )


def load_bpe_tokenizer(
    name_or_path: str | Path = "mixed_v4096",
    *,
    corpora_dir: str | Path = DEFAULT_CORPORA_DIR,
) -> ByteLevelBPE:
    """Load a pre-fitted ``ByteLevelBPE`` JSON tokenizer (``V=4096``, ``8192``, or ``16384``)."""
    raw_name = str(name_or_path)
    cdir = Path(corpora_dir)
    if raw_name in _TOKENIZER_ALIASES:
        path = cdir / _TOKENIZER_ALIASES[raw_name]
        if not path.exists() and raw_name in ("v16384", "mixed_v16384"):
            alt = cdir / "bpe_mixed_v16384.json"
            if alt.exists():
                path = alt
    else:
        p = Path(name_or_path)
        path = p if p.exists() else (cdir / p)
    if not path.exists():
        raise FileNotFoundError(
            f"BPE tokenizer not found at {path}. Run prepare_corpora.py first."
        )
    return ByteLevelBPE.load(path)


# ---------------------------------------------------------------------------
# Corpus Loader (Zero-Copy mmap + Algorithmic & Tiny-CI Fallbacks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusSplit:
    """Contiguous raw-byte corpus with exact document end offsets."""

    name: str
    split: str
    data: np.ndarray  # uint8[N] (memmap or contiguous ndarray)
    doc_ends: np.ndarray  # int64[D], strictly increasing, doc_ends[-1] == len(data)
    domains: np.ndarray | None = None  # optional uint8[D] (0=fineweb, 1=code, 2=enwik8)
    answer_mask: np.ndarray | None = None  # optional bool[N] for algorithmic tasks

    @property
    def num_bytes(self) -> int:
        return len(self.data)

    @property
    def num_docs(self) -> int:
        return len(self.doc_ends)

    def doc_bounds(self, doc_idx: int) -> tuple[int, int]:
        idx = int(doc_idx)
        start = 0 if idx == 0 else int(self.doc_ends[idx - 1])
        end = int(self.doc_ends[idx])
        return start, end

    def get_doc_bytes(self, doc_idx: int) -> bytes:
        s, e = self.doc_bounds(doc_idx)
        return bytes(self.data[s:e])

    def get_doc_slice(self, doc_idx: int) -> np.ndarray:
        s, e = self.doc_bounds(doc_idx)
        return self.data[s:e]

    def get_doc_answer_mask(self, doc_idx: int) -> np.ndarray | None:
        if self.answer_mask is None:
            return None
        s, e = self.doc_bounds(doc_idx)
        return self.answer_mask[s:e]

    def iter_docs(self, start: int = 0, limit: int | None = None) -> Iterator[bytes]:
        end = self.num_docs if limit is None else min(self.num_docs, int(start) + int(limit))
        for idx in range(int(start), end):
            yield self.get_doc_bytes(idx)


def _make_tiny_ci_split(split: str) -> CorpusSplit:
    repeat = 6 if split == "train" else 2
    docs = list(_TINY_CI_DOCS) * repeat
    chunks: list[bytes] = []
    ends: list[int] = []
    offset = 0
    for d in docs:
        chunks.append(d)
        offset += len(d)
        ends.append(offset)
    arr = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    return CorpusSplit(
        name="tiny_ci",
        split=split,
        data=arr,
        doc_ends=np.asarray(ends, dtype=np.int64),
    )


def load_corpus_split(
    corpus: str,
    split: str = "train",
    *,
    corpora_dir: str | Path = DEFAULT_CORPORA_DIR,
    algo_bytes: int = 200_000,
    algo_seed: int = 104,
) -> CorpusSplit:
    """Load any Round 104 corpus split (``enwik8``, ``fineweb``, ``nemotron_code``,
    ``mixed``, ``algorithmic``, or ``tiny_ci``)."""
    corpus_key = str(corpus).strip().lower()
    split_key = str(split).strip().lower()

    if corpus_key == "tiny_ci":
        return _make_tiny_ci_split(split_key)

    if corpus_key == "algorithmic":
        algo_mod = _load_sibling_module("eval_algorithmic")
        data_arr, doc_ends, ans_mask = algo_mod.generate_algorithmic_corpus(
            split_key, n_bytes=int(algo_bytes), seed=int(algo_seed)
        )
        return CorpusSplit(
            name="algorithmic",
            split=split_key,
            data=data_arr,
            doc_ends=doc_ends,
            answer_mask=ans_mask,
        )

    valid_disk = {
        "enwik8": ("train", "val", "test"),
        "fineweb": ("train", "val"),
        "code": ("train", "val"),
        "nemotron_code": ("train", "val"),
        "mixed": ("train", "val"),
    }
    if corpus_key not in valid_disk:
        raise ValueError(
            f"Unknown corpus {corpus!r}. Expected one of {(*valid_disk, 'algorithmic', 'tiny_ci')}."
        )
    if split_key not in valid_disk[corpus_key]:
        raise ValueError(
            f"Split {split!r} not available for corpus {corpus_key!r}; "
            f"expected one of {valid_disk[corpus_key]}."
        )

    cdir = Path(corpora_dir)
    disk_prefix = f"{corpus_key}_{split_key}"
    bin_path = cdir / f"{disk_prefix}.bin"
    if not bin_path.exists() and corpus_key in ("code", "nemotron_code"):
        alt_key = "nemotron_code" if corpus_key == "code" else "code"
        alt_prefix = f"{alt_key}_{split_key}"
        alt_bin = cdir / f"{alt_prefix}.bin"
        if alt_bin.exists():
            disk_prefix = alt_prefix
            bin_path = alt_bin
    docs_path = cdir / f"{disk_prefix}_docs.npy"
    domains_path = cdir / f"{disk_prefix}_domains.npy"

    if not bin_path.exists():
        raise FileNotFoundError(
            f"Corpus file {bin_path} not found. Run prepare_corpora.py first "
            f"(or pass corpus='tiny_ci' for synthetic unit tests)."
        )

    data_mmap = np.memmap(bin_path, dtype=np.uint8, mode="r")
    if docs_path.exists():
        doc_ends = np.load(docs_path).astype(np.int64, copy=False)
    else:
        doc_ends = np.asarray([len(data_mmap)], dtype=np.int64)
    domains = np.load(domains_path) if domains_path.exists() else None
    return CorpusSplit(
        name=corpus_key,
        split=split_key,
        data=data_mmap,
        doc_ends=doc_ends,
        domains=domains,
    )


# ---------------------------------------------------------------------------
# Packed Multi-Document Batch Sampler (Byte & BPE + Exact Cartesia BPB Tracking)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedBatch:
    """Packed multi-document batch with exact document-boundary isolation & BPB counters."""

    input_ids: np.ndarray  # int32[B, L]
    targets: np.ndarray  # int32[B, L], ignore_index=-100 at doc ends & padded tails
    doc_id: np.ndarray  # int32[B, L], non-decreasing per row, -1 on padded tail slots
    pos_ids: np.ndarray  # int32[B, L], resets to 0 at every doc start (0 on padded tails)
    n_valid_tokens: int
    n_raw_bytes: int  # exact predicted UTF-8 bytes corresponding to valid targets
    n_span_bytes: int  # total raw UTF-8 bytes in the source spans covering this batch
    mode: str  # "byte" or "bpe"
    answer_mask: np.ndarray | None = None  # optional bool[B, L] aligned to targets
    n_answer_tokens: int = 0
    n_answer_bytes: int = 0
    ignore_index: int = IGNORE_INDEX


def _encode_doc_units(
    doc_bytes: bytes,
    *,
    bpe: ByteLevelBPE | None,
    doc_answer_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Convert one document's raw bytes into ``(unit_ids, unit_byte_lens, unit_ans_mask)``."""
    if bpe is None:
        ids = np.frombuffer(doc_bytes, dtype=np.uint8).astype(np.int32)
        blens = np.ones((len(ids),), dtype=np.int32)
        ans = (
            np.asarray(doc_answer_mask, dtype=np.bool_)
            if doc_answer_mask is not None
            else None
        )
        return ids, blens, ans

    ids = bpe.encode_array(doc_bytes)
    blens = bpe.token_byte_lengths(ids)
    if doc_answer_mask is None:
        return ids, blens, None

    # Map byte-level answer mask strictly onto each token's exact byte span [start, end)
    ans_b = np.asarray(doc_answer_mask, dtype=np.bool_)
    ans_tok = np.zeros((len(ids),), dtype=np.bool_)
    byte_cur = 0
    for ti, bl in enumerate(blens.tolist()):
        end_b = byte_cur + bl
        if end_b <= len(ans_b) and bool(ans_b[byte_cur:end_b].any()):
            ans_tok[ti] = True
        byte_cur = end_b
    return ids, blens, ans_tok


def pack_documents_to_batches(
    docs: Sequence[bytes],
    *,
    batch_size: int,
    seq_len: int,
    bpe: ByteLevelBPE | None = None,
    doc_answer_masks: Sequence[np.ndarray] | None = None,
    ignore_index: int = IGNORE_INDEX,
    drop_last_incomplete_batch: bool = False,
) -> list[PackedBatch]:
    """Deterministically pack an ordered sequence of raw UTF-8 documents into ``PackedBatch``es.

    Guarantees:
      - ``doc_id`` is non-decreasing across active slots in every row (``-1`` on tail padding).
      - ``targets`` NEVER crosses a document boundary (``targets[b, t] == ignore_index`` at the
        final unit of every document and on every padded tail slot).
      - ``pos_ids`` resets to ``0`` at every document start (and on continuation window starts).
      - Exact ``n_valid_tokens`` and ``n_raw_bytes`` are tracked for exact Cartesia BPB.
    """
    b_sz = int(batch_size)
    s_len = int(seq_len)
    if b_sz <= 0 or s_len <= 1:
        raise ValueError(f"batch_size ({b_sz}) must be > 0 and seq_len ({s_len}) must be > 1")

    mode = "bpe" if bpe is not None else "byte"
    has_ans = doc_answer_masks is not None

    # Pack sequentially into individual rows first, then group into batches of size b_sz.
    rows_inp: list[np.ndarray] = []
    rows_tgt: list[np.ndarray] = []
    rows_doc: list[np.ndarray] = []
    rows_pos: list[np.ndarray] = []
    rows_ans: list[np.ndarray] = []
    rows_meta: list[tuple[int, int, int, int, int]] = []  # (valid_tok, raw_b, span_b, ans_tok, ans_b)

    cur_inp = np.zeros((s_len,), dtype=np.int32)
    cur_tgt = np.full((s_len,), int(ignore_index), dtype=np.int32)
    cur_doc = np.full((s_len,), -1, dtype=np.int32)
    cur_pos = np.zeros((s_len,), dtype=np.int32)
    cur_ans = np.zeros((s_len,), dtype=np.bool_)
    cursor = 0
    row_doc_id = 0
    row_valid_tok = 0
    row_raw_bytes = 0
    row_span_bytes = 0
    row_ans_tok = 0
    row_ans_bytes = 0

    def _flush_row() -> None:
        nonlocal cur_inp, cur_tgt, cur_doc, cur_pos, cur_ans
        nonlocal cursor, row_doc_id, row_valid_tok, row_raw_bytes, row_span_bytes
        nonlocal row_ans_tok, row_ans_bytes
        if cursor == 0:
            return
        rows_inp.append(cur_inp)
        rows_tgt.append(cur_tgt)
        rows_doc.append(cur_doc)
        rows_pos.append(cur_pos)
        if has_ans:
            rows_ans.append(cur_ans)
        rows_meta.append(
            (row_valid_tok, row_raw_bytes, row_span_bytes, row_ans_tok, row_ans_bytes)
        )
        cur_inp = np.zeros((s_len,), dtype=np.int32)
        cur_tgt = np.full((s_len,), int(ignore_index), dtype=np.int32)
        cur_doc = np.full((s_len,), -1, dtype=np.int32)
        cur_pos = np.zeros((s_len,), dtype=np.int32)
        cur_ans = np.zeros((s_len,), dtype=np.bool_)
        cursor = 0
        row_doc_id = 0
        row_valid_tok = 0
        row_raw_bytes = 0
        row_span_bytes = 0
        row_ans_tok = 0
        row_ans_bytes = 0

    for d_idx, raw_doc in enumerate(docs):
        if len(raw_doc) < 2:
            continue
        d_ans = doc_answer_masks[d_idx] if doc_answer_masks is not None else None
        units, blens, u_ans = _encode_doc_units(raw_doc, bpe=bpe, doc_answer_mask=d_ans)
        n_u = len(units)
        if n_u < 2:
            continue

        u_off = 0
        while u_off < n_u:
            rem_slots = s_len - cursor
            if rem_slots <= 0:
                _flush_row()
                rem_slots = s_len

            rem_u = n_u - u_off
            if rem_u == 1:
                # Single trailing unit from a previous long doc was already predicted at end of prior row
                break

            take = min(rem_slots, rem_u)
            sl_end = cursor + take
            cur_inp[cursor:sl_end] = units[u_off : u_off + take]
            cur_doc[cursor:sl_end] = row_doc_id
            cur_pos[cursor:sl_end] = np.arange(take, dtype=np.int32)

            # Determine how many of these `take` slots have a valid next-unit target inside the SAME doc
            if u_off + take < n_u:
                # Document continues beyond this row -> all `take` positions predict the next in-doc unit!
                n_pred = take
                tgt_slice = units[u_off + 1 : u_off + take + 1]
                tgt_blens = blens[u_off + 1 : u_off + take + 1]
                tgt_ans = u_ans[u_off + 1 : u_off + take + 1] if u_ans is not None else None
            else:
                # Document finishes inside this slice -> last slot has target = ignore_index (-100)
                n_pred = take - 1
                tgt_slice = units[u_off + 1 : u_off + take]
                tgt_blens = blens[u_off + 1 : u_off + take]
                tgt_ans = u_ans[u_off + 1 : u_off + take] if u_ans is not None else None

            if n_pred > 0:
                cur_tgt[cursor : cursor + n_pred] = tgt_slice
                row_valid_tok += n_pred
                row_raw_bytes += int(tgt_blens.sum())
                if tgt_ans is not None:
                    cur_ans[cursor : cursor + n_pred] = tgt_ans
                    row_ans_tok += int(tgt_ans.sum())
                    row_ans_bytes += int(tgt_blens[tgt_ans].sum())

            row_span_bytes += int(blens[u_off : u_off + take].sum())
            cursor = sl_end
            u_off += take

            if u_off >= n_u:
                row_doc_id += 1
            else:
                # Continuation of same document starts a fresh row
                _flush_row()

    _flush_row()

    if not rows_inp:
        return []

    batches: list[PackedBatch] = []
    n_rows = len(rows_inp)
    for start in range(0, n_rows, b_sz):
        end = start + b_sz
        if end > n_rows and drop_last_incomplete_batch:
            break
        actual = min(end, n_rows) - start
        inp_b = np.zeros((b_sz, s_len), dtype=np.int32)
        tgt_b = np.full((b_sz, s_len), int(ignore_index), dtype=np.int32)
        doc_b = np.full((b_sz, s_len), -1, dtype=np.int32)
        pos_b = np.zeros((b_sz, s_len), dtype=np.int32)
        ans_b = np.zeros((b_sz, s_len), dtype=np.bool_) if has_ans else None

        b_vtok = 0
        b_rbytes = 0
        b_sbytes = 0
        b_atok = 0
        b_abytes = 0

        for r in range(actual):
            idx = start + r
            inp_b[r] = rows_inp[idx]
            tgt_b[r] = rows_tgt[idx]
            doc_b[r] = rows_doc[idx]
            pos_b[r] = rows_pos[idx]
            if ans_b is not None:
                ans_b[r] = rows_ans[idx]
            vt, rb, sb, at, ab = rows_meta[idx]
            b_vtok += vt
            b_rbytes += rb
            b_sbytes += sb
            b_atok += at
            b_abytes += ab

        batches.append(
            PackedBatch(
                input_ids=inp_b,
                targets=tgt_b,
                doc_id=doc_b,
                pos_ids=pos_b,
                n_valid_tokens=b_vtok,
                n_raw_bytes=b_rbytes,
                n_span_bytes=b_sbytes,
                mode=mode,
                answer_mask=ans_b,
                n_answer_tokens=b_atok,
                n_answer_bytes=b_abytes,
                ignore_index=int(ignore_index),
            )
        )
    return batches


class PackedBatchSampler:
    """Deterministic streaming packed multi-document sampler for byte or BPE training."""

    def __init__(
        self,
        corpus: CorpusSplit,
        *,
        batch_size: int,
        seq_len: int,
        bpe: ByteLevelBPE | None = None,
        seed: int = 104,
        shuffle_docs: bool = True,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if corpus.num_docs <= 0:
            raise ValueError(f"Corpus {corpus.name}/{corpus.split} has zero documents")
        self.corpus = corpus
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.bpe = bpe
        self.mode = "bpe" if bpe is not None else "byte"
        self.shuffle_docs = bool(shuffle_docs)
        self.ignore_index = int(ignore_index)
        self._rng = np.random.default_rng(int(seed))
        self._order: np.ndarray = np.arange(corpus.num_docs, dtype=np.int64)
        if self.shuffle_docs:
            self._rng.shuffle(self._order)
        self._order_pos: int = 0

        # Active document buffer for streaming long docs across rows without losing bytes
        self._buf_units: np.ndarray | None = None
        self._buf_blens: np.ndarray | None = None
        self._buf_ans: np.ndarray | None = None
        self._buf_off: int = 0

    def _next_doc_units(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        for _ in range(self.corpus.num_docs + 1):
            if self._order_pos >= len(self._order):
                self._order_pos = 0
                if self.shuffle_docs:
                    self._rng.shuffle(self._order)
            doc_idx = int(self._order[self._order_pos])
            self._order_pos += 1
            raw = self.corpus.get_doc_bytes(doc_idx)
            if len(raw) < 2:
                continue
            d_ans = self.corpus.get_doc_answer_mask(doc_idx)
            units, blens, u_ans = _encode_doc_units(raw, bpe=self.bpe, doc_answer_mask=d_ans)
            if len(units) >= 2:
                return units, blens, u_ans
        raise RuntimeError(f"No document with >= 2 units found in {self.corpus.name}/{self.corpus.split}")

    def _fill_row(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, tuple[int, int, int, int, int]]:
        s_len = self.seq_len
        has_ans = self.corpus.answer_mask is not None
        inp = np.zeros((s_len,), dtype=np.int32)
        tgt = np.full((s_len,), self.ignore_index, dtype=np.int32)
        doc = np.full((s_len,), -1, dtype=np.int32)
        pos = np.zeros((s_len,), dtype=np.int32)
        ans = np.zeros((s_len,), dtype=np.bool_) if has_ans else None

        cursor = 0
        row_doc_id = 0
        v_tok = 0
        r_bytes = 0
        s_bytes = 0
        a_tok = 0
        a_bytes = 0

        while cursor < s_len:
            if self._buf_units is None or self._buf_off >= len(self._buf_units) - 1:
                self._buf_units, self._buf_blens, self._buf_ans = self._next_doc_units()
                self._buf_off = 0

            units = self._buf_units
            blens = self._buf_blens
            u_ans = self._buf_ans
            assert blens is not None
            n_u = len(units)
            rem_slots = s_len - cursor
            rem_u = n_u - self._buf_off
            take = min(rem_slots, rem_u)

            sl_end = cursor + take
            inp[cursor:sl_end] = units[self._buf_off : self._buf_off + take]
            doc[cursor:sl_end] = row_doc_id
            pos[cursor:sl_end] = np.arange(take, dtype=np.int32)

            if self._buf_off + take < n_u:
                n_pred = take
                tgt_slice = units[self._buf_off + 1 : self._buf_off + take + 1]
                tgt_blens = blens[self._buf_off + 1 : self._buf_off + take + 1]
                tgt_ans = u_ans[self._buf_off + 1 : self._buf_off + take + 1] if u_ans is not None else None
            else:
                n_pred = take - 1
                tgt_slice = units[self._buf_off + 1 : self._buf_off + take]
                tgt_blens = blens[self._buf_off + 1 : self._buf_off + take]
                tgt_ans = u_ans[self._buf_off + 1 : self._buf_off + take] if u_ans is not None else None

            if n_pred > 0:
                tgt[cursor : cursor + n_pred] = tgt_slice
                v_tok += n_pred
                r_bytes += int(tgt_blens.sum())
                if tgt_ans is not None and ans is not None:
                    ans[cursor : cursor + n_pred] = tgt_ans
                    a_tok += int(tgt_ans.sum())
                    a_bytes += int(tgt_blens[tgt_ans].sum())

            s_bytes += int(blens[self._buf_off : self._buf_off + take].sum())
            cursor = sl_end
            self._buf_off += take

            if self._buf_off >= n_u:
                self._buf_units = None
                self._buf_blens = None
                self._buf_ans = None
                self._buf_off = 0
                row_doc_id += 1

        return inp, tgt, doc, pos, ans, (v_tok, r_bytes, s_bytes, a_tok, a_bytes)

    def next_batch(self) -> PackedBatch:
        b_sz = self.batch_size
        s_len = self.seq_len
        has_ans = self.corpus.answer_mask is not None
        inp_b = np.zeros((b_sz, s_len), dtype=np.int32)
        tgt_b = np.full((b_sz, s_len), self.ignore_index, dtype=np.int32)
        doc_b = np.full((b_sz, s_len), -1, dtype=np.int32)
        pos_b = np.zeros((b_sz, s_len), dtype=np.int32)
        ans_b = np.zeros((b_sz, s_len), dtype=np.bool_) if has_ans else None

        tot_v = tot_rb = tot_sb = tot_at = tot_ab = 0
        for r in range(b_sz):
            inp, tgt, doc, pos, ans, meta = self._fill_row()
            inp_b[r] = inp
            tgt_b[r] = tgt
            doc_b[r] = doc
            pos_b[r] = pos
            if ans_b is not None and ans is not None:
                ans_b[r] = ans
            tot_v += meta[0]
            tot_rb += meta[1]
            tot_sb += meta[2]
            tot_at += meta[3]
            tot_ab += meta[4]

        return PackedBatch(
            input_ids=inp_b,
            targets=tgt_b,
            doc_id=doc_b,
            pos_ids=pos_b,
            n_valid_tokens=tot_v,
            n_raw_bytes=tot_rb,
            n_span_bytes=tot_sb,
            mode=self.mode,
            answer_mask=ans_b,
            n_answer_tokens=tot_at,
            n_answer_bytes=tot_ab,
            ignore_index=self.ignore_index,
        )

    def __iter__(self) -> Iterator[PackedBatch]:
        while True:
            yield self.next_batch()


def build_paired_eval_batches(
    docs: Sequence[bytes],
    *,
    bpe: ByteLevelBPE,
    batch_size: int,
    seq_len_byte: int,
    seq_len_bpe: int | None = None,
    max_eval_bytes: int | None = None,
    doc_answer_masks: Sequence[np.ndarray] | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Build exact paired byte-level and BPE-level validation batches over IDENTICAL UTF-8 spans."""
    selected_docs: list[bytes] = []
    selected_masks: list[np.ndarray] | None = [] if doc_answer_masks is not None else None
    acc_bytes = 0

    for idx, d in enumerate(docs):
        if len(d) < 2:
            continue
        if max_eval_bytes is not None and acc_bytes >= int(max_eval_bytes) and selected_docs:
            break
        selected_docs.append(d)
        if selected_masks is not None and doc_answer_masks is not None:
            selected_masks.append(doc_answer_masks[idx])
        acc_bytes += len(d)

    byte_batches = pack_documents_to_batches(
        selected_docs,
        batch_size=int(batch_size),
        seq_len=int(seq_len_byte),
        bpe=None,
        doc_answer_masks=selected_masks,
        ignore_index=int(ignore_index),
    )
    bpe_batches = pack_documents_to_batches(
        selected_docs,
        batch_size=int(batch_size),
        seq_len=int(seq_len_bpe if seq_len_bpe is not None else seq_len_byte),
        bpe=bpe,
        doc_answer_masks=selected_masks,
        ignore_index=int(ignore_index),
    )

    byte_valid_tokens = sum(b.n_valid_tokens for b in byte_batches)
    byte_raw_bytes = sum(b.n_raw_bytes for b in byte_batches)
    bpe_valid_tokens = sum(b.n_valid_tokens for b in bpe_batches)
    bpe_raw_bytes = sum(b.n_raw_bytes for b in bpe_batches)
    bpe_span_bytes = sum(b.n_span_bytes for b in bpe_batches)

    return {
        "docs": selected_docs,
        "byte_batches": byte_batches,
        "bpe_batches": bpe_batches,
        "stats": {
            "num_docs": len(selected_docs),
            "total_span_bytes": acc_bytes,
            "byte_batches": len(byte_batches),
            "bpe_batches": len(bpe_batches),
            "byte_valid_tokens": byte_valid_tokens,
            "byte_raw_bytes": byte_raw_bytes,
            "bpe_valid_tokens": bpe_valid_tokens,
            "bpe_raw_bytes": bpe_raw_bytes,
            "bpe_span_bytes": bpe_span_bytes,
            "bytes_per_token": float(bpe_raw_bytes) / float(max(1, bpe_valid_tokens)),
            "tokens_per_byte": float(bpe_valid_tokens) / float(max(1, bpe_raw_bytes)),
        },
    }


def build_corpus_eval_batches(
    corpus: CorpusSplit,
    *,
    bpe: ByteLevelBPE,
    batch_size: int,
    seq_len_byte: int,
    seq_len_bpe: int | None = None,
    max_eval_bytes: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Extract deterministic leading held-out spans from ``corpus`` and build paired eval batches.

    When ``max_eval_bytes`` is ``None`` (default), evaluates the FULL split (e.g., all
    ``5,000,000`` bytes of canonical ``enwik8_val``/``enwik8_test``, or the complete
    ``tiny_ci`` split for unit tests). Pass an explicit integer (or
    :func:`default_max_eval_bytes`) to cap evaluation bytes.
    """
    docs: list[bytes] = []
    masks: list[np.ndarray] | None = [] if corpus.answer_mask is not None else None
    acc = 0
    cap = None if max_eval_bytes is None else int(max_eval_bytes)
    for idx in range(corpus.num_docs):
        d = corpus.get_doc_bytes(idx)
        if len(d) < 2:
            continue
        docs.append(d)
        if masks is not None:
            m = corpus.get_doc_answer_mask(idx)
            assert m is not None
            masks.append(m)
        acc += len(d)
        if cap is not None and acc >= cap:
            break
    return build_paired_eval_batches(
        docs,
        bpe=bpe,
        batch_size=batch_size,
        seq_len_byte=seq_len_byte,
        seq_len_bpe=seq_len_bpe,
        max_eval_bytes=cap,
        doc_answer_masks=masks,
        ignore_index=ignore_index,
    )


# ---------------------------------------------------------------------------
# Cartesia Part 2 Perturbation Engine (Real Held-Out Validation Bytes!)
# ---------------------------------------------------------------------------


def perturb_typos_10pct(text: str, *, rate: float = 0.10, seed: int = 104) -> str:
    """Deterministic ~10% character swap / delete / insert perturbations on ASCII letters."""
    rng = np.random.default_rng(int(seed))
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    chars = list(text)
    out: list[str] = []
    i = 0
    n = len(chars)
    p_rate = float(rate)

    while i < n:
        ch = chars[i]
        is_ascii_alpha = ("a" <= ch <= "z") or ("A" <= ch <= "Z")
        if is_ascii_alpha and rng.random() < p_rate:
            op = float(rng.random())
            if (
                op < 0.45
                and i + 1 < n
                and (("a" <= chars[i + 1] <= "z") or ("A" <= chars[i + 1] <= "Z"))
            ):
                # Adjacent swap
                out.append(chars[i + 1])
                out.append(ch)
                i += 2
                continue
            if op < 0.72:
                # Deletion
                i += 1
                continue
            # Insertion of a random ASCII letter after ch
            ins = alphabet[int(rng.integers(0, len(alphabet)))]
            out.append(ch)
            out.append(ins.upper() if ch.isupper() else ins)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def perturb_casing_spongebob(text: str, *, seed: int = 105) -> str:
    """Deterministic SpongeBob alternating / random case flips on ASCII letters."""
    rng = np.random.default_rng(int(seed))
    out: list[str] = []
    letter_idx = 0
    for ch in text:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            make_upper = (letter_idx % 2 == 0) ^ (rng.random() < 0.18)
            out.append(ch.upper() if make_upper else ch.lower())
            letter_idx += 1
        else:
            out.append(ch)
    return "".join(out)


def perturb_whitespace_indent(text: str, *, seed: int = 106) -> str:
    """Deterministic tab <-> 2-space <-> 4-space indent perturbations + extra inline spaces."""
    rng = np.random.default_rng(int(seed))
    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []

    for li, line in enumerate(lines):
        stripped = line.lstrip(" \t")
        lead_raw = line[: len(line) - len(stripped)]
        # Normalize existing leading indent width (tab = 4 cols)
        indent_cols = sum(4 if c == "\t" else 1 for c in lead_raw)
        if indent_cols > 0:
            mode = li % 3
            if mode == 0:
                lead = "\t" * max(1, (indent_cols + 3) // 4) + ("  " if indent_cols % 4 else "")
            elif mode == 1:
                lead = " " * max(2, indent_cols // 2)
            else:
                lead = " " * (indent_cols + 2)
        else:
            lead = "  " if (li % 3 == 0) else ("\t" if li % 5 == 0 else "")

        parts: list[str] = []
        for ch in stripped:
            if ch == " ":
                r = float(rng.random())
                if r < 0.40:
                    parts.append("  ")
                elif r < 0.60:
                    parts.append("   ")
                elif r < 0.72:
                    parts.append("\t")
                else:
                    parts.append(" ")
            elif ch == "\t":
                parts.append("  " if (rng.random() < 0.5) else "    ")
            else:
                parts.append(ch)
        out_lines.append(lead + "".join(parts))
    return "".join(out_lines)


def _classify_utf8_scripts(text: str) -> set[str]:
    scripts: set[str] = set()
    for ch in text:
        code = ord(ch)
        if code < 128:
            continue
        if 0x0400 <= code <= 0x04FF:
            scripts.add("cyrillic")
        elif (0x4E00 <= code <= 0x9FFF) or (0x3040 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF):
            scripts.add("cjk")
        elif 0x0370 <= code <= 0x03FF:
            scripts.add("greek")
        elif 0x0600 <= code <= 0x06FF:
            scripts.add("arabic")
        elif 0x00C0 <= code <= 0x024F:
            scripts.add("latin_ext")
        elif 0x2190 <= code <= 0x22FF:
            scripts.add("math")
    return scripts


def extract_enwik8_multilingual_docs(
    enwik8_val: CorpusSplit,
    *,
    target_bytes: int = 32_768,
) -> tuple[list[bytes], dict[str, Any]]:
    """Extract real non-ASCII UTF-8 XML/Wikipedia spans from ``enwik8_val``.

    Selects paragraphs and interwiki/multilingual lines rich in Cyrillic, CJK, Greek,
    Arabic, accented Latin, and math symbols so the resulting stream is 100% genuine
    held-out ``enwik8_val`` UTF-8 with high multi-byte density.
    """
    candidates: list[tuple[float, int, bytes, set[str]]] = []
    for doc_idx in range(enwik8_val.num_docs):
        raw = enwik8_val.get_doc_bytes(doc_idx)
        # Extract contiguous non-ASCII-rich line blocks inside each Wikipedia page
        lines = raw.splitlines(keepends=True)
        block: list[bytes] = []
        block_non_ascii = 0
        block_total = 0

        def _commit_block(cur_doc_idx: int = doc_idx) -> None:
            nonlocal block, block_non_ascii, block_total
            if block and block_non_ascii >= 8 and block_total >= 48:
                blob = b"".join(block)
                try:
                    txt = blob.decode("utf-8")
                except UnicodeDecodeError:
                    txt = ""
                if txt:
                    scripts = _classify_utf8_scripts(txt)
                    density = float(block_non_ascii) / float(block_total)
                    candidates.append((density + 0.08 * len(scripts), cur_doc_idx, blob, scripts))
            block = []
            block_non_ascii = 0
            block_total = 0

        for ln in lines:
            na = sum(1 for b in ln if b >= 128)
            ratio = float(na) / float(max(1, len(ln)))
            if na >= 4 and ratio >= 0.06:
                block.append(ln)
                block_non_ascii += na
                block_total += len(ln)
            else:
                _commit_block()
        _commit_block()

    # Sort deterministically by richness (script diversity + non-ASCII density), tie-broken by doc_idx
    candidates.sort(key=lambda item: (-item[0], item[1]))

    docs: list[bytes] = []
    covered_scripts: set[str] = set()
    total_b = 0
    non_ascii_b = 0
    for _score, _didx, blob, scripts in candidates:
        docs.append(blob)
        covered_scripts.update(scripts)
        total_b += len(blob)
        non_ascii_b += sum(1 for b in blob if b >= 128)
        if total_b >= int(target_bytes):
            break

    meta = {
        "num_spans": len(docs),
        "total_bytes": total_b,
        "non_ascii_bytes": non_ascii_b,
        "non_ascii_ratio": round(float(non_ascii_b) / float(max(1, total_b)), 4),
        "scripts_present": sorted(covered_scripts),
    }
    return docs, meta


def measure_bpe_fragmentation(
    bpe: ByteLevelBPE,
    clean_docs: Sequence[bytes],
    perturbed_docs: Sequence[bytes],
) -> dict[str, Any]:
    """Quantify exact BPE token-fragmentation blowup (``tok/B`` vs ``clean``)."""
    c_bytes = sum(len(d) for d in clean_docs)
    p_bytes = sum(len(d) for d in perturbed_docs)
    c_toks = sum(len(bpe.encode(d)) for d in clean_docs)
    p_toks = sum(len(bpe.encode(d)) for d in perturbed_docs)

    bpt_clean = float(c_bytes) / float(max(1, c_toks))
    bpt_pert = float(p_bytes) / float(max(1, p_toks))
    tpb_clean = float(c_toks) / float(max(1, c_bytes))
    tpb_pert = float(p_toks) / float(max(1, p_bytes))
    blowup = tpb_pert / max(1e-12, tpb_clean)

    return {
        "raw_bytes_clean": int(c_bytes),
        "raw_bytes_perturbed": int(p_bytes),
        "tokens_clean": int(c_toks),
        "tokens_perturbed": int(p_toks),
        "bytes_per_token_clean": round(bpt_clean, 4),
        "bytes_per_token_perturbed": round(bpt_pert, 4),
        "tokens_per_byte_clean": round(tpb_clean, 6),
        "tokens_per_byte_perturbed": round(tpb_pert, 6),
        "fragmentation_blowup": round(blowup, 4),
        "raw_token_ratio": round(float(p_toks) / float(max(1, c_toks)), 4),
    }


def _collect_val_docs_up_to(split: CorpusSplit, target_bytes: int) -> list[bytes]:
    out: list[bytes] = []
    acc = 0
    for idx in range(split.num_docs):
        raw = split.get_doc_bytes(idx)
        if len(raw) < 64:
            continue
        # Cap individual overly huge docs to keep clean mix balanced across domains
        if len(raw) > 4096:
            # Trim safely on UTF-8 boundary
            raw = raw[:4096].decode("utf-8", errors="ignore").encode("utf-8")
        out.append(raw)
        acc += len(raw)
        if acc >= int(target_bytes):
            break
    return out


def build_cartesia_perturbation_suite(
    *,
    corpora_dir: str | Path = DEFAULT_CORPORA_DIR,
    bpe: ByteLevelBPE | None = None,
    target_bytes_per_regime: int = 32_768,
    seed: int = 104,
    clean_docs_override: Sequence[bytes] | None = None,
    multilingual_docs_override: Sequence[bytes] | None = None,
) -> dict[str, Any]:
    """Build all 5 Cartesia Part 2 perturbation regimes on REAL held-out validation bytes.

    Sources ``clean`` balanced from ``fineweb_val`` + ``nemotron_code_val`` + ``enwik8_val``
    and ``multilingual_utf8`` directly from non-ASCII-rich spans of ``enwik8_val``.
    """
    t_bytes = int(target_bytes_per_regime)
    multilingual_meta: dict[str, Any] = {}

    if clean_docs_override is not None:
        clean_docs = [bytes(d) for d in clean_docs_override if len(d) >= 2]
    else:
        fw_val = load_corpus_split("fineweb", "val", corpora_dir=corpora_dir)
        code_val = load_corpus_split("nemotron_code", "val", corpora_dir=corpora_dir)
        wiki_val = load_corpus_split("enwik8", "val", corpora_dir=corpora_dir)

        fw_docs = _collect_val_docs_up_to(fw_val, int(t_bytes * 0.40))
        code_docs = _collect_val_docs_up_to(code_val, int(t_bytes * 0.40))
        wiki_docs = _collect_val_docs_up_to(wiki_val, int(t_bytes * 0.20))

        # Interleave smoothly across the 3 real validation domains
        clean_docs = []
        max_len = max(len(fw_docs), len(code_docs), len(wiki_docs))
        for i in range(max_len):
            if i < len(fw_docs):
                clean_docs.append(fw_docs[i])
            if i < len(code_docs):
                clean_docs.append(code_docs[i])
            if i < len(wiki_docs):
                clean_docs.append(wiki_docs[i])

    if multilingual_docs_override is not None:
        multi_docs = [bytes(d) for d in multilingual_docs_override if len(d) >= 2]
        total_mb = sum(len(d) for d in multi_docs)
        na_mb = sum(sum(1 for b in d if b >= 128) for d in multi_docs)
        multilingual_meta = {
            "num_spans": len(multi_docs),
            "total_bytes": total_mb,
            "non_ascii_bytes": na_mb,
            "non_ascii_ratio": round(float(na_mb) / float(max(1, total_mb)), 4),
        }
    else:
        wiki_val = load_corpus_split("enwik8", "val", corpora_dir=corpora_dir)
        multi_docs, multilingual_meta = extract_enwik8_multilingual_docs(
            wiki_val, target_bytes=t_bytes
        )

    typos_docs = [
        perturb_typos_10pct(d.decode("utf-8"), rate=0.10, seed=int(seed) + idx).encode("utf-8")
        for idx, d in enumerate(clean_docs)
    ]
    casing_docs = [
        perturb_casing_spongebob(d.decode("utf-8"), seed=int(seed) + 10_000 + idx).encode("utf-8")
        for idx, d in enumerate(clean_docs)
    ]
    ws_docs = [
        perturb_whitespace_indent(d.decode("utf-8"), seed=int(seed) + 20_000 + idx).encode("utf-8")
        for idx, d in enumerate(clean_docs)
    ]

    regimes_docs: dict[str, list[bytes]] = {
        "clean": clean_docs,
        "typos_10pct": typos_docs,
        "casing_spongebob": casing_docs,
        "whitespace_indent": ws_docs,
        "multilingual_utf8": multi_docs,
    }

    regimes_out: dict[str, dict[str, Any]] = {}
    for name in PERTURBATION_REGIMES:
        docs_list = regimes_docs[name]
        entry: dict[str, Any] = {
            "docs": docs_list,
            "num_docs": len(docs_list),
            "total_bytes": int(sum(len(d) for d in docs_list)),
        }
        if bpe is not None:
            entry["bpe_fragmentation"] = measure_bpe_fragmentation(bpe, clean_docs, docs_list)
        if name == "multilingual_utf8":
            entry["multilingual_meta"] = multilingual_meta
        regimes_out[name] = entry

    return {
        "regimes": list(PERTURBATION_REGIMES),
        "seed": int(seed),
        "bpe_vocab_size": int(bpe.vocab_size) if bpe is not None else None,
        "data": regimes_out,
    }


def build_perturbation_eval_batches(
    suite: dict[str, Any],
    *,
    bpe: ByteLevelBPE,
    batch_size: int,
    seq_len_byte: int,
    seq_len_bpe: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, dict[str, Any]]:
    """Convert every Cartesia Part 2 perturbation regime into paired byte & BPE eval batches."""
    out: dict[str, dict[str, Any]] = {}
    for regime in suite["regimes"]:
        entry = suite["data"][regime]
        paired = build_paired_eval_batches(
            entry["docs"],
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=seq_len_byte,
            seq_len_bpe=seq_len_bpe,
            ignore_index=ignore_index,
        )
        if "bpe_fragmentation" in entry:
            paired["bpe_fragmentation"] = entry["bpe_fragmentation"]
        out[regime] = paired
    return out
