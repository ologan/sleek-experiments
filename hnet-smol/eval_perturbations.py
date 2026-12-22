# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cartesia *From Tokens to Bytes* Part 2 Character-Level Robustness & Perturbation Suite.

Evaluates all 4 controlled H-Net Smol baselines (``bpe_smol``, ``byte_smol``, ``hnet1_smol``,
``hnet2_smol``) across 5 deterministic perturbation regimes:
  1. ``clean``             — Clean English prose & Python code baseline
  2. ``typos_10pct``       — Deterministic 10% character typos / adjacent swaps
  3. ``casing``            — Deterministic random casing (``sPoNgEbOb`` + ALL CAPS spans)
  4. ``whitespace_indent`` — Whitespace & Python indentation shifts (2/6-space/tab + extra spaces)
  5. ``multilingual_utf8`` — Non-ASCII / multi-byte UTF-8 streams (French, German, Japanese,
                             Cyrillic, Greek/math symbols)

Quantifies:
  - Exact BPE token-fragmentation blowup (``tokens_perturbed / tokens_clean`` and bytes/token drop)
  - Exact apples-to-apples Bits-Per-Byte (``BPB``) and ``ΔBPB = BPB_perturbed - BPB_clean``
  - H-Net adaptive chunking ratio & ``|``-delimited boundaries under perturbation!

Usage:
  SLEEK_DSL_BLOCK=torch python eval_perturbations.py --cpu-demo --steps 20
  SLEEK_DSL_BLOCK=torch python eval_perturbations.py --cpu-demo --steps 20 --json-out perturb_cpu.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(mod_name: str) -> ModuleType:
    path = _THIS_DIR / f"{mod_name}.py"
    ns_key = f"hnet_smol.{mod_name}"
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
        raise ImportError(f"Could not locate local module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_bench_mod = _load_local_module("benchmark_suite")
_cfg_mod = _load_local_module("config")

ByteLevelBPE = _bench_mod.ByteLevelBPE
MULTI_DOMAIN_CORPUS = _bench_mod.MULTI_DOMAIN_CORPUS
VARIANTS = _cfg_mod.VARIANTS
evaluate_model_bpb_f64 = _bench_mod.evaluate_model_bpb_f64
run_4way_benchmark = _bench_mod.run_4way_benchmark

__all__ = [
    "PERTURBATION_REGIMES",
    "build_perturbation_suite",
    "measure_bpe_fragmentation",
    "perturb_casing",
    "perturb_typos_10pct",
    "perturb_whitespace_indent",
    "run_perturbation_eval",
]

PERTURBATION_REGIMES: tuple[str, ...] = (
    "clean",
    "typos_10pct",
    "casing",
    "whitespace_indent",
    "multilingual_utf8",
)

CLEAN_EVAL_TEXT: str = (
    "def dynamic_chunk_smol(hidden, probs, target_ratio=6.0):\n"
    "    boundaries = [1 if (idx == 0 or p >= 0.5) else 0 for idx, p in enumerate(probs)]\n"
    "    selected = [h for h, flag in zip(hidden, boundaries) if flag == 1]\n"
    "    return selected, sum(boundaries) / max(1, len(boundaries))\n\n"
    + MULTI_DOMAIN_CORPUS["english"]
    + "\n"
    + MULTI_DOMAIN_CORPUS["python"]
)

MULTILINGUAL_EVAL_TEXT: str = (
    "Français: L'apprentissage hiérarchique évite la fragmentation des sous-mots accentués (éèêëàâçôûü).\n"
    "Deutsch: Zeichenbasierte Modelle überwinden Wörterbuchgrenzen für zusammengesetzte Begriffe.\n"
    "日本語: 動的チャンク分割は多言語UTF-8バイト列でも一貫した圧縮率と予測精度を維持します。\n"
    "Русский: Иерархическая сегментация байтов устойчива к редким морфемам и сдвигам регистра.\n"
    "Ελληνικά & Math: ∀x ∈ ℝⁿ, ∇_θ L_ratio(F, G) = (N/(N−1))·(N·F − 1) → 0.\n"
)


# ---------------------------------------------------------------------------
# Deterministic Character-Level Perturbation Generators
# ---------------------------------------------------------------------------


def perturb_typos_10pct(text: str, *, rate: float = 0.10, seed: int = 103) -> str:
    """Apply deterministic ~10% character typos (adjacent swaps & alphanumeric substitutions)."""
    rng = np.random.default_rng(int(seed))
    chars = list(text)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if ch.isalnum() and rng.random() < float(rate):
            if i + 1 < n and chars[i + 1].isalnum() and rng.random() < 0.55:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
                i += 2
                continue
            repl = alphabet[int(rng.integers(0, len(alphabet)))]
            if repl == ch.lower():
                repl = alphabet[(alphabet.index(repl) + 1) % len(alphabet)]
            chars[i] = repl.upper() if ch.isupper() else repl
        i += 1
    return "".join(chars)


def perturb_casing(text: str, *, seed: int = 104) -> str:
    """Apply deterministic ``sPoNgEbOb`` alternating/random casing + ALL CAPS spans."""
    rng = np.random.default_rng(int(seed))
    out: list[str] = []
    letter_idx = 0
    for ch in text:
        if ch.isalpha():
            # Alternate SpongeBob casing with occasional ALL-CAPS bursts
            if (letter_idx % 2 == 0) ^ (rng.random() < 0.15):
                out.append(ch.upper())
            else:
                out.append(ch.lower())
            letter_idx += 1
        else:
            out.append(ch)
    return "".join(out)


def perturb_whitespace_indent(text: str, *, seed: int = 105) -> str:
    """Apply deterministic whitespace & Python indentation shifts (mixed indents + irregular spacing)."""
    rng = np.random.default_rng(int(seed))
    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []
    for li, line in enumerate(lines):
        stripped = line.lstrip(" ")
        n_lead = len(line) - len(stripped)
        if n_lead > 0:
            # Shift 4-space Python indents to irregular tab / 2-space / 6-space indents
            if li % 3 == 0:
                lead = "\t" + " " * (n_lead // 2)
            elif li % 3 == 1:
                lead = " " * (n_lead + 2)
            else:
                lead = " " * max(1, n_lead - 2)
        else:
            lead = "  " if (li % 2 == 0) else " "
        # Deterministically perturb intra-line spaces token-by-token
        parts: list[str] = []
        for ch in stripped:
            if ch == " ":
                r = rng.random()
                if r < 0.45:
                    parts.append("  ")
                elif r < 0.65:
                    parts.append("\t")
                else:
                    parts.append(" ")
            else:
                parts.append(ch)
        out_lines.append(lead + "".join(parts))
    return "".join(out_lines)


def build_perturbation_suite(*, seed: int = 103) -> dict[str, str]:
    """Build all 5 deterministic Cartesia Part 2 perturbation test strings."""
    return {
        "clean": CLEAN_EVAL_TEXT,
        "typos_10pct": perturb_typos_10pct(CLEAN_EVAL_TEXT, rate=0.10, seed=seed),
        "casing": perturb_casing(CLEAN_EVAL_TEXT, seed=seed + 1),
        "whitespace_indent": perturb_whitespace_indent(CLEAN_EVAL_TEXT, seed=seed + 2),
        "multilingual_utf8": MULTILINGUAL_EVAL_TEXT,
    }


# ---------------------------------------------------------------------------
# Exact BPE Token-Fragmentation Blowup & 4-Model Robustness Evaluation
# ---------------------------------------------------------------------------


def measure_bpe_fragmentation(
    bpe: Any,
    clean_text: str,
    perturbed_text: str,
) -> dict[str, Any]:
    """Quantify BPE token-fragmentation blowup (``tokens_perturbed / tokens_clean`` & density blowup)."""
    clean_b = clean_text.encode("utf-8")
    pert_b = perturbed_text.encode("utf-8")
    toks_clean = bpe.encode(clean_b)
    toks_pert = bpe.encode(pert_b)

    n_tok_c = max(1, len(toks_clean))
    n_tok_p = max(1, len(toks_pert))
    n_byt_c = max(1, len(clean_b))
    n_byt_p = max(1, len(pert_b))

    bpt_clean = float(n_byt_c) / float(n_tok_c)
    bpt_pert = float(n_byt_p) / float(n_tok_p)
    # Length-normalized fragmentation: how many MORE tokens per UTF-8 byte BPE emits vs clean text!
    density_blowup = bpt_clean / max(1e-9, bpt_pert)
    raw_token_ratio = float(n_tok_p) / float(n_tok_c)

    return {
        "tokens_clean": n_tok_c,
        "tokens_perturbed": n_tok_p,
        "utf8_bytes_clean": n_byt_c,
        "utf8_bytes_perturbed": n_byt_p,
        "bytes_per_token_clean": round(bpt_clean, 3),
        "bytes_per_token_perturbed": round(bpt_pert, 3),
        "raw_token_ratio": round(raw_token_ratio, 3),
        "token_density_blowup": round(density_blowup, 3),
    }


def run_perturbation_eval(
    *,
    models: dict[str, Any] | None = None,
    params_by_variant: dict[str, dict[str, np.ndarray]] | None = None,
    bpe: Any | None = None,
    train_steps: int = 20,
    seed: int = 0,
    max_windows: int = 6,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate all 4 models across the 5 Cartesia Part 2 robustness regimes.

    If ``models`` / ``params_by_variant`` / ``bpe`` are not provided, first trains the 4
    parameter-budget-matched baselines via ``run_4way_benchmark(mode='cpu_demo')``.
    """
    bench_summary: dict[str, Any] | None = None
    if models is None or params_by_variant is None or bpe is None:
        bench = run_4way_benchmark(
            mode="cpu_demo",
            steps=int(train_steps),
            seed=int(seed),
            verbose=verbose,
            return_artifacts=True,
        )
        artifacts = bench.pop("_artifacts")
        bpe = artifacts["bpe"]
        models = artifacts["models"]
        params_by_variant = artifacts["params"]
        bench_summary = bench

    suite = build_perturbation_suite(seed=int(seed) + 103)
    clean_text = suite["clean"]

    # 1. Measure BPE fragmentation blowup on each perturbation regime
    fragmentation: dict[str, dict[str, Any]] = {}
    for regime, text in suite.items():
        fragmentation[regime] = measure_bpe_fragmentation(bpe, clean_text, text)

    # 2. Evaluate exact BPB & delta_bpb across all 4 variants on all 5 regimes
    eval_matrix: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    clean_bpb_by_variant: dict[str, float] = {}

    for variant in VARIANTS:
        mdl = models[variant]
        prm = params_by_variant[variant]
        clean_res = evaluate_model_bpb_f64(mdl, prm, clean_text, bpe=bpe, max_windows=max_windows)
        clean_bpb_by_variant[variant] = float(clean_res["bpb"])
        for regime in PERTURBATION_REGIMES:
            res = (
                clean_res
                if regime == "clean"
                else evaluate_model_bpb_f64(mdl, prm, suite[regime], bpe=bpe, max_windows=max_windows)
            )
            bpb_val = float(res["bpb"])
            delta = bpb_val - clean_bpb_by_variant[variant]
            eval_matrix[variant][regime] = {
                "bpb": round(bpb_val, 4),
                "delta_bpb": round(delta, 4),
                "effective_compression": res["effective_compression"],
                "stage_empirical_ratios": res["stage_empirical_ratios"],
                "num_predicted_units": res["num_predicted_units"],
                "num_predicted_utf8_bytes": res["num_predicted_utf8_bytes"],
                "stage0_boundary_sample": res["stage0_boundary_sample"],
            }

    if verbose:
        print("\n=== Cartesia Part 2 Character-Level Perturbation & Robustness Suite ===")
        print(
            f"{'Regime':18s} | {'BPE Frag (tok/B)':16s} | {'bpe_smol ΔBPB':14s} | "
            f"{'byte_smol ΔBPB':14s} | {'hnet1_smol ΔBPB':15s} | {'hnet2_smol ΔBPB':15s}"
        )
        print("-" * 106)
        for regime in PERTURBATION_REGIMES:
            fr = fragmentation[regime]
            frag_str = f"{fr['token_density_blowup']:.2f}x ({fr['bytes_per_token_perturbed']:.2f}B/t)"
            cols = [
                f"{eval_matrix[v][regime]['bpb']:.3f} ({eval_matrix[v][regime]['delta_bpb']:+.3f})"
                for v in VARIANTS
            ]
            print(f"{regime:18s} | {frag_str:16s} | {cols[0]:14s} | {cols[1]:14s} | {cols[2]:15s} | {cols[3]:15s}")

    return {
        "regimes": list(PERTURBATION_REGIMES),
        "bpe_vocab_size": int(bpe.vocab_size),
        "bpe_fragmentation": fragmentation,
        "models": eval_matrix,
        "train_benchmark": bench_summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cartesia Part 2 Perturbation & Robustness Suite for H-Net Smol")
    ap.add_argument("--cpu-demo", action="store_true", help="Train 4 CPU baselines and run perturbation suite")
    ap.add_argument("--steps", type=int, default=20, help="CPU training steps before perturbation eval")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    report = run_perturbation_eval(train_steps=int(args.steps), seed=int(args.seed), verbose=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote perturbation report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
