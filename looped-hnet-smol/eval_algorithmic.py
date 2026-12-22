# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 104 Deterministic Byte-Level Algorithmic Reasoning Generator & Evaluator.

100% PyTorch-free, zero private ``sleek._*`` imports, and zero external runtime
dependencies (Python standard library + ``numpy`` only).

Implements 4 strictly verifiable tasks with disjoint In-Distribution (ID) vs
Out-of-Distribution (OOD) depth/length splits:
  1. ``carry_add``     — Multi-digit carry addition (ID: 2-3 digits, OOD: 4-6 digits)
  2. ``bracket_depth`` — Nested ``()[]{}`` depth & matching state (ID: depth 1-3, OOD: 4-6)
  3. ``var_bind``      — Multi-hop variable assignment chains (ID: 1-2 hops, OOD: 3-5 hops)
  4. ``char_count``    — Exact character counting & reversal (ID: len 4-8, OOD: len 9-14)

Every document uses ``=`` as its final prompt/answer delimiter (answer spans strictly
after the last ``=`` through ``\\n``) so we can compute BOTH:
  - Exact **answer-span BPB** (Cartesia normalized across byte & BPE models!)
  - **Exact-match accuracy** under teacher-forced argmax OR greedy autoregressive decode.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


def _load_data_pipeline() -> ModuleType:
    this_dir = Path(__file__).resolve().parent
    path = this_dir / "data_pipeline.py"
    ns_key = "looped_hnet_smol.data_pipeline"
    cached = sys.modules.get(ns_key)
    if cached is not None:
        return cached
    existing = sys.modules.get("data_pipeline")
    existing_file = getattr(existing, "__file__", None) if existing is not None else None
    if existing is not None and existing_file and Path(existing_file).resolve() == path:
        sys.modules[ns_key] = existing
        return existing
    spec = importlib.util.spec_from_file_location(ns_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_dp = _load_data_pipeline()
ByteLevelBPE = _dp.ByteLevelBPE
IGNORE_INDEX = _dp.IGNORE_INDEX
LN2 = _dp.LN2
PackedBatch = _dp.PackedBatch
pack_documents_to_batches = _dp.pack_documents_to_batches

__all__ = [
    "ALGO_TASKS",
    "AlgorithmicExample",
    "build_algorithmic_eval_batches",
    "compute_bracket_answer",
    "evaluate_greedy_exact_match",
    "generate_algorithmic_corpus",
    "generate_task_examples",
    "score_answer_span_metrics",
    "verify_algorithmic_doc",
]

ALGO_TASKS: tuple[str, ...] = (
    "carry_add",
    "bracket_depth",
    "var_bind",
    "char_count",
)

# Real words + synthetic syllables strictly partitioned into ID (4-8) and OOD (9-14)
_ID_WORDS: tuple[str, ...] = (
    "apple", "berry", "black", "bytes", "carry", "chunk", "cloud", "coder",
    "depth", "digit", "draft", "embed", "graph", "hnet", "index", "kernel",
    "layer", "level", "llama", "local", "loops", "mamba", "match", "matrix",
    "merge", "model", "norms", "parse", "patch", "prime", "query", "radix",
    "range", "route", "scale", "shift", "slice", "smol", "spark", "stack",
    "state", "steam", "strip", "sweep", "table", "token", "trace", "train",
    "tuple", "value", "vector", "width", "world", "write", "letter", "pepper",
    "butter", "coffee", "banana", "bubble", "commit", "buffer", "mapper",
    "runner", "tensor", "packet", "scalar", "string", "switch", "metric",
)

_OOD_WORDS: tuple[str, ...] = (
    "strawberry", "blackwell", "algorithm", "attention", "benchmark", "broadcast",
    "character", "checkpoint", "compressor", "concurrent", "continuous", "curriculum",
    "deduplicate", "derivative", "dimension", "embeddings", "evaluation", "expression",
    "fragmented", "generalize", "generation", "gradients", "hierarchy", "hyperparam",
    "identifier", "indication", "inference", "initialize", "instrument", "javascript",
    "laboratory", "losslessly", "matplotlib", "membership", "middleware", "mississippi",
    "multilayer", "newsletter", "normalizer", "operations", "optimizing", "parameters",
    "percentage", "persistent", "polynomial", "precompute", "prediction", "processing",
    "programming", "propagated", "quantizing", "recurrence", "regression", "repetition",
    "resolution", "scheduling", "sequential", "simulation", "statistics", "subproblem",
    "subroutine", "summarizer", "tensorflow", "throughput", "tokenizers", "transforms",
    "validation", "vocabulary", "whitespace", "bookkeeper", "assessment", "committee",
)

_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (("(", ")"), ("[", "]"), ("{", "}"))
_OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSE_TO_OPEN: dict[str, str] = {")": "(", "]": "[", "}": "{"}
_VAR_NAMES: tuple[str, ...] = tuple("abcdefghjkmnpqrstuvwxyz")


@dataclass(frozen=True)
class AlgorithmicExample:
    """Single verifiable byte-level algorithmic reasoning example."""

    task: str
    split: str  # "train", "id", or "ood"
    prompt: str  # ends with final "="
    answer: str  # without trailing "\n"
    doc: str  # prompt + answer + "\n"
    difficulty: int  # digits / nesting depth / hops / word len

    @property
    def doc_bytes(self) -> bytes:
        return self.doc.encode("utf-8")

    @property
    def prompt_bytes(self) -> bytes:
        return self.prompt.encode("utf-8")

    @property
    def answer_bytes_with_nl(self) -> bytes:
        return (self.answer + "\n").encode("utf-8")

    @property
    def answer_mask(self) -> np.ndarray:
        raw = self.doc_bytes
        eq_idx = raw.rfind(b"=")
        mask = np.zeros((len(raw),), dtype=np.bool_)
        mask[eq_idx + 1 :] = True
        return mask


def _prompt_bucket_is_id_val(prompt: str) -> bool:
    """Deterministic 20% hash holdout separating ``id`` eval strictly from ``train``."""
    h = int.from_bytes(hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).digest(), "little")
    return (h % 5) == 0


# ---------------------------------------------------------------------------
# Task 1: Multi-Digit Carry Addition (ID: 2-3 digits, OOD: 4-6 digits)
# ---------------------------------------------------------------------------


def _count_addition_carries(a: int, b: int) -> int:
    carry = 0
    carries = 0
    while a > 0 or b > 0:
        s = (a % 10) + (b % 10) + carry
        if s >= 10:
            carry = 1
            carries += 1
        else:
            carry = 0
        a //= 10
        b //= 10
    return carries


def _sample_carry_add(rng: np.random.Generator, *, is_ood: bool) -> tuple[str, str, int]:
    n_digits = int(rng.choice([4, 5, 6] if is_ood else [2, 3]))
    lo = 10 ** (n_digits - 1)
    hi = 10**n_digits

    # Bias ~75% of examples toward multi-carry chains
    want_multi_carry = float(rng.random()) < 0.75
    min_carries = max(2, n_digits - 1)
    a = b = 0
    for _ in range(12):
        if want_multi_carry:
            # Generate high digits (5-9) with occasional 9s to trigger cascading carries
            da = rng.integers(4, 10, size=n_digits)
            db = rng.integers(4, 10, size=n_digits)
            a = int("".join(str(int(x)) for x in da))
            b = int("".join(str(int(x)) for x in db))
        else:
            a = int(rng.integers(lo, hi))
            b = int(rng.integers(lo, hi))
        if not want_multi_carry or _count_addition_carries(a, b) >= min_carries:
            break

    prompt = f"{a}+{b}="
    answer = str(a + b)
    return prompt, answer, n_digits


# ---------------------------------------------------------------------------
# Task 2: Nested Bracket Depth & Matching State (ID: depth 1-3, OOD: 4-6)
# ---------------------------------------------------------------------------


def compute_bracket_answer(expr: str) -> tuple[int, str]:
    """Authoritative stack machine computing ``(max_depth, 'OK' | 'ERR')`` for ``expr``."""
    stack: list[str] = []
    max_depth = 0
    ok = True
    for ch in expr:
        if ch in _OPEN_TO_CLOSE:
            stack.append(ch)
            max_depth = max(max_depth, len(stack))
        elif ch in _CLOSE_TO_OPEN:
            if stack and stack[-1] == _CLOSE_TO_OPEN[ch]:
                stack.pop()
            else:
                ok = False
                if stack:
                    stack.pop()
    if stack:
        ok = False
    return max_depth, ("OK" if ok else "ERR")


def _build_nested_expr(rng: np.random.Generator, target_depth: int, cur_depth: int = 0) -> str:
    atoms = "abcdefghxyz0123"
    if cur_depth >= target_depth:
        return atoms[int(rng.integers(0, len(atoms)))]

    op_c, cl_c = _BRACKET_PAIRS[int(rng.integers(0, len(_BRACKET_PAIRS)))]
    prefix = atoms[int(rng.integers(0, len(atoms)))] if rng.random() < 0.65 else ""
    inner = _build_nested_expr(rng, target_depth, cur_depth + 1)

    # Optionally attach a shallower sibling branch for richer nesting structure
    sibling = ""
    if cur_depth < target_depth - 1 and rng.random() < 0.35:
        sib_depth = int(rng.integers(cur_depth + 1, target_depth))
        sibling = _build_nested_expr(rng, sib_depth, cur_depth + 1)

    return f"{op_c}{prefix}{inner}{sibling}{cl_c}"


def _sample_bracket_depth(rng: np.random.Generator, *, is_ood: bool) -> tuple[str, str, int]:
    target_d = int(rng.choice([4, 5, 6] if is_ood else [1, 2, 3]))
    expr = _build_nested_expr(rng, target_d, 0)

    # ~40% ERR (half mismatched closer, half dropped closer) while preserving peak open depth
    if float(rng.random()) < 0.40:
        close_indices = [i for i, ch in enumerate(expr) if ch in _CLOSE_TO_OPEN]
        if close_indices:
            pick = int(close_indices[int(rng.integers(0, len(close_indices)))])
            if float(rng.random()) < 0.50:
                # Mismatch closer type
                wrong_opts = [c for c in _CLOSE_TO_OPEN if c != expr[pick]]
                wrong = wrong_opts[int(rng.integers(0, len(wrong_opts)))]
                expr = expr[:pick] + wrong + expr[pick + 1 :]
            else:
                # Drop a closer (unclosed expression)
                expr = expr[:pick] + expr[pick + 1 :]

    depth, status = compute_bracket_answer(expr)
    prompt = f"{expr}="
    answer = f"{depth}:{status}"
    return prompt, answer, depth


# ---------------------------------------------------------------------------
# Task 3: Multi-Hop Variable Assignment Chain (ID: 1-2 hops, OOD: 3-5 hops)
# ---------------------------------------------------------------------------


def _sample_var_bind(rng: np.random.Generator, *, is_ood: bool) -> tuple[str, str, int]:
    hops = int(rng.choice([3, 4, 5] if is_ood else [1, 2]))
    n_vars = hops + 1
    chosen_idx = rng.choice(len(_VAR_NAMES), size=n_vars, replace=False)
    vnames = [_VAR_NAMES[int(i)] for i in chosen_idx]

    val = int(rng.integers(1, 10))
    stmts = [f"{vnames[0]}={val}"]
    for h in range(1, n_vars):
        delta = int(rng.integers(1, 6))
        if val >= delta and float(rng.random()) < 0.35:
            val -= delta
            stmts.append(f"{vnames[h]}={vnames[h - 1]}-{delta}")
        else:
            val += delta
            stmts.append(f"{vnames[h]}={vnames[h - 1]}+{delta}")

    query_var = vnames[-1]
    prompt = ";".join(stmts) + f"?{query_var}="
    answer = str(val)
    return prompt, answer, hops


# ---------------------------------------------------------------------------
# Task 4: Exact Character Counting & Reversal (ID: len 4-8, OOD: len 9-14)
# ---------------------------------------------------------------------------


def _sample_word_with_len(rng: np.random.Generator, *, is_ood: bool) -> str:
    pool = _OOD_WORDS if is_ood else _ID_WORDS
    lo, hi = (9, 14) if is_ood else (4, 8)
    if float(rng.random()) < 0.55:
        word = pool[int(rng.integers(0, len(pool)))]
        if lo <= len(word) <= hi:
            return word
    # Synthetic lower-case word biased to contain repeated letters for interesting counts
    wlen = int(rng.integers(lo, hi + 1))
    # Draw from a small per-word alphabet (5-8 letters) so repeats occur naturally
    k_alpha = int(rng.integers(4, 8))
    letters = "abcdefghijklmnopqrstuvwxyz"
    sub_idx = rng.choice(26, size=k_alpha, replace=False)
    sub = [letters[int(i)] for i in sub_idx]
    return "".join(sub[int(rng.integers(0, k_alpha))] for _ in range(wlen))


def _sample_char_count(rng: np.random.Generator, *, is_ood: bool) -> tuple[str, str, int]:
    word = _sample_word_with_len(rng, is_ood=is_ood)
    if float(rng.random()) < 0.50:
        # Character counting: 80% pick a letter inside word, 20% pick any letter (allows 0 count)
        if float(rng.random()) < 0.80:
            ch = word[int(rng.integers(0, len(word)))]
        else:
            ch = "abcdefghijklmnopqrstuvwxyz"[int(rng.integers(0, 26))]
        prompt = f"count({ch},{word})="
        answer = str(word.count(ch))
    else:
        prompt = f"rev({word})="
        answer = word[::-1]
    return prompt, answer, len(word)


# ---------------------------------------------------------------------------
# Independent Ground-Truth Verifier
# ---------------------------------------------------------------------------


def verify_algorithmic_doc(task: str, doc: str, *, expected_split: str | None = None) -> bool:
    """Independently re-parse and verify ground-truth correctness (and split bounds) of ``doc``."""
    if not doc.endswith("\n"):
        return False
    body = doc[:-1]
    eq_idx = body.rfind("=")
    if eq_idx <= 0:
        return False
    prompt_body = body[:eq_idx]
    ans = body[eq_idx + 1 :]

    if task == "carry_add":
        parts = prompt_body.split("+")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            return False
        a, b = int(parts[0]), int(parts[1])
        if ans != str(a + b):
            return False
        d = max(len(parts[0]), len(parts[1]))
        if expected_split in ("train", "id", "val") and not (2 <= d <= 3):
            return False
        return not (expected_split == "ood" and not 4 <= d <= 6)

    if task == "bracket_depth":
        depth, status = compute_bracket_answer(prompt_body)
        if ans != f"{depth}:{status}":
            return False
        if expected_split in ("train", "id", "val") and not (1 <= depth <= 3):
            return False
        return not (expected_split == "ood" and not 4 <= depth <= 6)

    if task == "var_bind":
        if "?" not in prompt_body:
            return False
        chain_str, query_var = prompt_body.rsplit("?", 1)
        stmts = chain_str.split(";")
        env: dict[str, int] = {}
        for idx, st in enumerate(stmts):
            if "=" not in st:
                return False
            lhs, rhs = st.split("=", 1)
            if idx == 0:
                if not rhs.lstrip("-").isdigit():
                    return False
                env[lhs] = int(rhs)
            else:
                if "+" in rhs:
                    src, delta = rhs.split("+", 1)
                    if src not in env or not delta.isdigit():
                        return False
                    env[lhs] = env[src] + int(delta)
                elif "-" in rhs:
                    src, delta = rhs.split("-", 1)
                    if src not in env or not delta.isdigit():
                        return False
                    env[lhs] = env[src] - int(delta)
                else:
                    return False
        if query_var not in env or ans != str(env[query_var]):
            return False
        hops = len(stmts) - 1
        if expected_split in ("train", "id", "val") and not (1 <= hops <= 2):
            return False
        return not (expected_split == "ood" and not 3 <= hops <= 5)

    if task == "char_count":
        if prompt_body.startswith("count(") and prompt_body.endswith(")"):
            inner = prompt_body[len("count(") : -1]
            ch, word = inner.split(",", 1)
            if len(ch) != 1 or ans != str(word.count(ch)):
                return False
            wlen = len(word)
        elif prompt_body.startswith("rev(") and prompt_body.endswith(")"):
            word = prompt_body[len("rev(") : -1]
            if ans != word[::-1]:
                return False
            wlen = len(word)
        else:
            return False
        if expected_split in ("train", "id", "val") and not (4 <= wlen <= 8):
            return False
        return not (expected_split == "ood" and not 9 <= wlen <= 14)

    raise ValueError(f"Unknown algorithmic task {task!r}")


# ---------------------------------------------------------------------------
# Corpus & Eval Batch Builders
# ---------------------------------------------------------------------------

_TASK_SAMPLERS: dict[str, Callable[..., tuple[str, str, int]]] = {
    "carry_add": _sample_carry_add,
    "bracket_depth": _sample_bracket_depth,
    "var_bind": _sample_var_bind,
    "char_count": _sample_char_count,
}


def _normalize_split(split: str) -> str:
    s = str(split).strip().lower()
    if s == "val":
        return "id"
    if s not in ("train", "id", "ood"):
        raise ValueError(f"Algorithmic split must be 'train', 'id'/'val', or 'ood', got {split!r}")
    return s


def generate_task_examples(
    task: str,
    split: str,
    *,
    n_examples: int,
    seed: int = 104,
) -> list[AlgorithmicExample]:
    """Generate ``n_examples`` unique, strictly split-isolated, verified examples for ``task``."""
    if task not in _TASK_SAMPLERS:
        raise ValueError(f"Unknown algorithmic task {task!r}; expected one of {ALGO_TASKS}")
    norm_split = _normalize_split(split)
    is_ood = norm_split == "ood"
    # Derive deterministic per-(task, split, seed) RNG seed
    task_idx = ALGO_TASKS.index(task)
    split_salt = {"train": 1009, "id": 2027, "ood": 3049}[norm_split]
    rng = np.random.default_rng(int(seed) * 100_003 + task_idx * 997 + split_salt)

    sampler = _TASK_SAMPLERS[task]
    examples: list[AlgorithmicExample] = []
    seen_prompts: set[str] = set()
    max_attempts = max(2000, int(n_examples) * 40)

    for _ in range(max_attempts):
        if len(examples) >= int(n_examples):
            break
        prompt, answer, diff = sampler(rng, is_ood=is_ood)
        # Strict disjointness between train and id via deterministic prompt hash
        if norm_split == "train" and _prompt_bucket_is_id_val(prompt):
            continue
        if norm_split == "id" and not _prompt_bucket_is_id_val(prompt):
            continue
        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        doc = f"{prompt}{answer}\n"
        examples.append(
            AlgorithmicExample(
                task=task,
                split=norm_split,
                prompt=prompt,
                answer=answer,
                doc=doc,
                difficulty=diff,
            )
        )

    if len(examples) < int(n_examples):
        raise RuntimeError(
            f"Only generated {len(examples)}/{n_examples} unique examples for {task}/{norm_split}"
        )
    return examples


def generate_algorithmic_corpus(
    split: str,
    *,
    n_bytes: int,
    seed: int = 104,
    tasks: Sequence[str] = ALGO_TASKS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a contiguous multi-task algorithmic UTF-8 corpus.

    Returns ``(bytes_arr: uint8[N], doc_ends: int64[D], answer_mask: bool[N])`` where
    ``answer_mask`` is ``True`` strictly on answer bytes after the final ``=`` (including ``\\n``).
    """
    norm_split = _normalize_split(split)
    is_ood = norm_split == "ood"
    task_list = tuple(tasks)
    if not task_list:
        raise ValueError("tasks must be non-empty")
    for t in task_list:
        if t not in _TASK_SAMPLERS:
            raise ValueError(f"Unknown algorithmic task {t!r}")

    split_salt = {"train": 1009, "id": 2027, "ood": 3049}[norm_split]
    rng = np.random.default_rng(int(seed) * 65_537 + split_salt)

    chunks: list[bytes] = []
    masks: list[np.ndarray] = []
    doc_ends: list[int] = []
    total_b = 0
    step = 0

    while total_b < int(n_bytes):
        task = task_list[step % len(task_list)]
        step += 1
        sampler = _TASK_SAMPLERS[task]
        # Resample until prompt matches split hash partition for train vs id
        matched = False
        for _ in range(256):
            prompt, answer, _diff = sampler(rng, is_ood=is_ood)
            if norm_split == "train" and _prompt_bucket_is_id_val(prompt):
                continue
            if norm_split == "id" and not _prompt_bucket_is_id_val(prompt):
                continue
            matched = True
            break
        if not matched:
            raise RuntimeError(
                f"Failed to sample {task}/{norm_split} prompt matching split hash partition"
            )
        doc_bytes = f"{prompt}{answer}\n".encode()
        eq_idx = doc_bytes.rfind(b"=")
        ans_m = np.zeros((len(doc_bytes),), dtype=np.bool_)
        ans_m[eq_idx + 1 :] = True

        chunks.append(doc_bytes)
        masks.append(ans_m)
        total_b += len(doc_bytes)
        doc_ends.append(total_b)

    bytes_arr = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    ends_arr = np.asarray(doc_ends, dtype=np.int64)
    mask_arr = np.concatenate(masks, axis=0)
    return bytes_arr, ends_arr, mask_arr


def build_algorithmic_eval_batches(
    *,
    bpe: ByteLevelBPE | None = None,
    batch_size: int = 4,
    seq_len_byte: int = 256,
    seq_len_bpe: int | None = None,
    n_examples_per_task: int = 64,
    seed: int = 104,
    tasks: Sequence[str] = ALGO_TASKS,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Build fixed deterministic ID and OOD evaluation batches (raw-byte & optional BPE)
    with exact answer-span masks for every algorithmic task and overall aggregate."""
    task_list = tuple(tasks)
    out: dict[str, Any] = {
        "tasks": list(task_list),
        "n_examples_per_task": int(n_examples_per_task),
        "seed": int(seed),
        "splits": {},
    }

    for split_name in ("id", "ood"):
        per_task: dict[str, Any] = {}
        all_examples: list[AlgorithmicExample] = []

        for task in task_list:
            exs = generate_task_examples(
                task, split_name, n_examples=int(n_examples_per_task), seed=int(seed)
            )
            all_examples.extend(exs)
            docs = [ex.doc_bytes for ex in exs]
            masks = [ex.answer_mask for ex in exs]

            byte_batches = pack_documents_to_batches(
                docs,
                batch_size=int(batch_size),
                seq_len=int(seq_len_byte),
                bpe=None,
                doc_answer_masks=masks,
                ignore_index=int(ignore_index),
            )
            bpe_batches = (
                pack_documents_to_batches(
                    docs,
                    batch_size=int(batch_size),
                    seq_len=int(seq_len_bpe if seq_len_bpe is not None else seq_len_byte),
                    bpe=bpe,
                    doc_answer_masks=masks,
                    ignore_index=int(ignore_index),
                )
                if bpe is not None
                else None
            )
            per_task[task] = {
                "examples": exs,
                "byte_batches": byte_batches,
                "bpe_batches": bpe_batches,
                "n_byte_answer_bytes": int(sum(b.n_answer_bytes for b in byte_batches)),
                "n_bpe_answer_tokens": (
                    int(sum(b.n_answer_tokens for b in bpe_batches))
                    if bpe_batches is not None
                    else None
                ),
                "n_bpe_answer_bytes": (
                    int(sum(b.n_answer_bytes for b in bpe_batches))
                    if bpe_batches is not None
                    else None
                ),
            }

        all_docs = [ex.doc_bytes for ex in all_examples]
        all_masks = [ex.answer_mask for ex in all_examples]
        all_byte = pack_documents_to_batches(
            all_docs,
            batch_size=int(batch_size),
            seq_len=int(seq_len_byte),
            bpe=None,
            doc_answer_masks=all_masks,
            ignore_index=int(ignore_index),
        )
        all_bpe = (
            pack_documents_to_batches(
                all_docs,
                batch_size=int(batch_size),
                seq_len=int(seq_len_bpe if seq_len_bpe is not None else seq_len_byte),
                bpe=bpe,
                doc_answer_masks=all_masks,
                ignore_index=int(ignore_index),
            )
            if bpe is not None
            else None
        )

        out["splits"][split_name] = {
            "per_task": per_task,
            "all": {
                "examples": all_examples,
                "byte_batches": all_byte,
                "bpe_batches": all_bpe,
            },
        }
    return out


# ---------------------------------------------------------------------------
# Answer-Span BPB & Exact-Match Evaluators (Teacher-Forced + Greedy Decode)
# ---------------------------------------------------------------------------


def score_answer_span_metrics(
    logits: np.ndarray,
    batch: PackedBatch,
) -> dict[str, float]:
    """Compute exact answer-span Cartesia BPB & teacher-forced exact-match accuracy.

    ``logits`` has shape ``[B, L, V]``. Evaluates NLL and argmax strictly on positions
    where ``batch.answer_mask`` is ``True`` and ``batch.targets != batch.ignore_index``.
    """
    if batch.answer_mask is None:
        raise ValueError("PackedBatch.answer_mask is required for answer-span scoring")

    lg = np.asarray(logits, dtype=np.float64)
    tgts = batch.targets
    mask = batch.answer_mask & (tgts != int(batch.ignore_index))
    n_ans_tok = int(mask.sum())
    if n_ans_tok == 0 or batch.n_answer_bytes <= 0:
        return {
            "answer_bpb": float("nan"),
            "answer_nll_nats": float("nan"),
            "teacher_forced_token_acc": 0.0,
            "teacher_forced_exact_match": 0.0,
            "n_answer_tokens": 0,
            "n_answer_bytes": 0,
            "n_docs_scored": 0,
        }

    # Numerically stable log-softmax only at active answer-span rows
    ans_logits = lg[mask]  # [N_ans, V]
    ans_tgts = tgts[mask]  # [N_ans]
    m_val = ans_logits.max(axis=-1, keepdims=True)
    lse = m_val[:, 0] + np.log(np.exp(ans_logits - m_val).sum(axis=-1))
    target_logits = ans_logits[np.arange(n_ans_tok), ans_tgts]
    nll = lse - target_logits
    total_nll = float(nll.sum())

    preds = ans_logits.argmax(axis=-1)
    tok_acc = float((preds == ans_tgts).mean())

    # Document-level teacher-forced exact match: every answer slot in a packed doc matches
    full_preds = lg.argmax(axis=-1)
    docs_total = 0
    docs_exact = 0
    b_sz, _s_len = tgts.shape
    for r in range(b_sz):
        row_doc = batch.doc_id[r]
        row_mask = mask[r]
        for did in np.unique(row_doc[row_mask]).tolist():
            if did < 0:
                continue
            d_sel = row_mask & (row_doc == did)
            docs_total += 1
            if bool(np.all(full_preds[r, d_sel] == tgts[r, d_sel])):
                docs_exact += 1

    answer_bpb = total_nll / (float(batch.n_answer_bytes) * LN2)
    return {
        "answer_bpb": float(answer_bpb),
        "answer_nll_nats": float(total_nll / float(n_ans_tok)),
        "teacher_forced_token_acc": float(tok_acc),
        "teacher_forced_exact_match": float(docs_exact) / float(max(1, docs_total)),
        "n_answer_tokens": n_ans_tok,
        "n_answer_bytes": int(batch.n_answer_bytes),
        "n_docs_scored": docs_total,
    }


def evaluate_greedy_exact_match(
    examples: Sequence[AlgorithmicExample],
    generate_fn: Callable[[list[int], int], Sequence[int]],
    *,
    bpe: ByteLevelBPE | None = None,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Evaluate exact-match accuracy under greedy autoregressive decoding.

    ``generate_fn(prompt_ids, max_new_tokens)`` returns the newly generated unit IDs
    (bytes ``0..255`` when ``bpe is None``, or BPE token IDs when ``bpe`` is provided).
    """
    n_total = len(examples)
    n_exact = 0
    samples: list[dict[str, Any]] = []

    for idx, ex in enumerate(examples):
        prompt_ids = bpe.encode(ex.prompt_bytes) if bpe is not None else list(ex.prompt_bytes)
        gen_ids = list(generate_fn(prompt_ids, int(max_new_tokens)))
        gen_bytes = bpe.decode(gen_ids) if bpe is not None else bytes(int(x) & 0xFF for x in gen_ids)
        gen_text = gen_bytes.decode("utf-8", errors="replace")
        pred_answer = gen_text.split("\n", 1)[0]
        is_exact = pred_answer == ex.answer
        if is_exact:
            n_exact += 1
        if idx < 5:
            samples.append(
                {
                    "prompt": ex.prompt,
                    "truth": ex.answer,
                    "pred": pred_answer,
                    "exact": is_exact,
                }
            )

    return {
        "exact_match": float(n_exact) / float(max(1, n_total)),
        "n_exact": n_exact,
        "n_total": n_total,
        "samples": samples,
    }
