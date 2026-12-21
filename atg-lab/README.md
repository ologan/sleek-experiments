# Arithmetic Tensor Geometry (ATG) — Open Holiday Learning Lab

A small, self-contained playground for building hands-on intuitions about **Arithmetic Tensor Geometry** (spatial wire costs, convex-hull half-perimeter, local linear restrictions, 2-way vs. 3-way obstructions, and Euclidean + $2^k$ two-error rigidities) and testing what they might tell us about **neural network building blocks** (SwiGLU, bilinear MLPs, attention, and quantized precision grids).

Inspired by [Simon V's (`@Simon_Vt`) holiday post on X](https://x.com/Simon_Vt/status/2135011734863925424):

> "as a small fun project over the holidays maybe learning some intuitions about arithmetic tensor geometry. it seems to be a useful framework and maybe we can derive some useful facts about neural networks using it in the open."
>
> "sure will write some short blog post(s) on it if i have time and it turns out to be fun to share insights"

> **Interactive browser toy:** Open [`explorer.html`](explorer.html) directly in any browser (offline, zero dependencies) or try the hosted interactive copy at [`https://ologan.com/labs/atg/`](https://ologan.com/labs/atg/).

## Design Principles

- **Runs on any laptop (CPU + NumPy only):** Every lesson, geometric identity, Smith Normal Form test, and neural-network probe runs in seconds with just `python3` and `numpy` — no GPU and no PyTorch required.
- **Honest scope:** Late-2026 Arithmetic Tensor Geometry preprints are active, unrefereed research. This lab focuses strictly on **verifiable finite-dimensional geometry and algebra** (convex-hull half-perimeter / Cauchy's mean-width identity, monotonicity under local linear restrictions, Strassen/Koszul 3-way lower bounds, exact $\mathbb{Z}/2^k\mathbb{Z}$ invariant factors) and treats all neural-network interpretations as **open, testable hypotheses** (see [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md)).
- **Optional GPU backend:** Passing `--backend sleek` on Lesson 3 runs the `BF16` unbiased stochastic-rounding sweeps on an NVIDIA Blackwell GPU via public `sleek.quant` / `sleek.ptx` primitives instead of NumPy.

## Quickstart (CPU, ~5 seconds)

```bash
cd atg-lab
python3 01_wire_geometry.py         # Sites in R^2: MST (2) vs Steiner (sqrt 3) vs half-perimeter (3/2), local restrictions, W & <2,2,2>
python3 02_swiglu_as_3tensor.py     # SwiGLU as restricted <d_ff>, exact Khatri-Rao spectra, 2-way SVD vs 3-way pruning (+ optional --weights)
python3 03_two_error_dyadic.py      # Exact Euclidean + 2^k two-error playground & BF16/SR/MXFP4/NF4 precision grids
python3 04_attention_routing.py     # 4-site Attention (Q,K,V,O), GQA sharing ratios, and 3-site triangle routing
```

Inspect real pretrained Llama / SmolLM2 / Qwen SwiGLU layers directly from a `.safetensors` file (zero external safetensors library required):

```bash
python3 02_swiglu_as_3tensor.py --weights /path/to/model.safetensors
```

Run the test suite:

```bash
pytest -q tests/
```

## Layout

| File | What it explores |
|---|---|
| [`explorer.html`](explorer.html) | Offline single-file interactive 2D Canvas toy: drag tensor sites to see MST vs. Fermat-Torricelli Steiner vs. half-perimeter, probe SwiGLU 3-site budgets, and play with Two-Error sliders. |
| [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md) | 7 concrete open questions / hypotheses for deriving neural-network facts in the open. |
| [`01_wire_geometry.py`](01_wire_geometry.py) | 2D site placements, Cauchy mean-width verification, monotonicity of local linear maps, $W$-tensor & Strassen $\langle 2,2,2\rangle$ 3-way bounds. |
| [`02_swiglu_as_3tensor.py`](02_swiglu_as_3tensor.py) | Exact Khatri-Rao Gram identity for all three mode spectra of SwiGLU without $O(d^3)$ memory, plus 2-way SVD vs. 3-way wire pruning cliffs. |
| [`03_two_error_dyadic.py`](03_two_error_dyadic.py) | Simultaneous Euclidean + $2^k$-divisible perturbations (real SVD vs. exact Smith Normal Form mod $2^k$) and dyadic GPU quantization (`BF16`, `BF16 SR`, `MXFP4 E2M1`, `NF4`). |
| [`04_attention_routing.py`](04_attention_routing.py) | Multi-head / GQA / MQA wire budgets and empirical associative-recall cliffs + 3-site triangle contraction floors. |
| [`atg_lab/`](atg_lab/) | Clean reusable library (`geometry.py`, `tensors.py`, `arithmetic.py`, `nn_probes.py`, `backends.py`). |

## Licence

BSD-3-Clause — see [`../LICENSE`](../LICENSE).
