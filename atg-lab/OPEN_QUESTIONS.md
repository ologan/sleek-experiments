# Open Questions: Arithmetic Tensor Geometry & Neural Networks

An open holiday scratchpad of concrete, testable questions connecting **Arithmetic Tensor Geometry (ATG)** concepts to neural network building blocks. Each question lists what is already mathematically established vs. what remains an open hypothesis to investigate empirically or prove.

> **Epistemic note:** The late-2026 Arithmetic Tensor Geometry preprints (`openai/math`, `perelmanai.github.io/atg`) and their formalisations are active, unrefereed research. The scripts in this folder stick strictly to **verifiable finite-dimensional geometry and algebra** (convex-hull half-perimeter / Cauchy mean width, local linear restriction monotonicity, 2-way flattenings vs. 3-way Strassen/Koszul bounds, integer Smith Normal Form mod $2^k$) and treat all neural-network connections as **open hypotheses to test**.

---

## 1. How much of $\langle d_{\text{ff}} \rangle$'s 3-way wire capacity do trained SwiGLU layers actually use?

- **Setup:** A bilinear GLU layer $y = W_{\text{down}}((W_{\text{gate}} x) \odot (W_{\text{up}} x))$ is literally the local linear restriction $(W_{\text{gate}}^\top, W_{\text{up}}^\top, W_{\text{down}})$ applied to the diagonal unit 3-tensor $\langle d_{\text{ff}} \rangle$.
- **Exact tool in this lab:** `khatri_rao_mode_spectra()` (`02_swiglu_as_3tensor.py`) computes the exact singular values of all three mode flattenings of the $d \times d \times d$ 3-tensor without materialising $O(d^3)$ memory, and accepts `--weights <model.safetensors>`.
- **Open question:** Across depth in a pretrained Transformer (layer 0 vs. middle vs. final layer), do the three mode-flattening effective ranks stay near $d_{\text{model}}$, or do trained networks collapse onto a much lower-rank 3-way subspace? Does the ratio of 3-way effective rank to 2-way matrix rank predict which layers survive pruning?

## 2. Where does SiLU (the nonlinearity inside SwiGLU) beat bilinear 3-tensor bounds?

- **Setup:** Removing SiLU leaves a pure degree-2 bilinear map (order-3 tensor). Adding $\operatorname{SiLU}(z) = z \sigma(z)$ introduces higher-order Taylor terms ($z^2, z^4, \dots$).
- **Open question:** On real hidden-state distributions, how much of SwiGLU's representation power lives in the degree-2 bilinear 3-tensor term vs. the non-polynomial gating saturation? Can we quantify the exact gap via `swiglu_compression_sweep(..., nonlinear=False)` vs. `nonlinear=True`?

## 3. Do 3-way Koszul / Strassen obstructions separate "hard-to-compress" MLPs with identical 2-way SVD spectra?

- **Setup:** Two 3-tensors can have identical 2-way flattening ranks (e.g., the $2\times 2\times 2$ $W$-tensor vs. $\langle 2 \rangle$, or $\langle 2,2,2 \rangle$ vs. $\langle 4 \rangle$) while having strictly different 3-way tensor rank and compression floors (`01_wire_geometry.py`).
- **Open question:** Can two trained MLP layers have nearly identical singular-value spectra in $(W_{\text{gate}}, W_{\text{up}}, W_{\text{down}})$ individually, yet sharply different 3-way joint interaction structure (detectable by Khatri-Rao spectra or Strassen/Koszul flattenings)?

## 4. Does ATG's Two-Error lens explain why block-scaled dyadic grids (`MXFP4` / `E8M0`) behave differently from uniform quantization?

- **Setup:** ATG's Two-Error Theorem studies approximations allowing both a small Euclidean error $\varepsilon$ and a $2^k$-divisible arithmetic error (`03_two_error_dyadic.py`). Real GPU formats (`BF16`, `FP8 E4M3`, `MXFP4 E2M1` with `E8M0` shared powers of two) live on dyadic rational lattices $2^e \cdot m$.
- **Open question:** Does enforcing a pure power-of-two shared block scale (`E8M0`) preserve 3-way tensor singular-value geometry better or worse than arbitrary floating-point block scales (`NF4` absmax) at matched bit-width, and when does unbiased stochastic rounding (`BF16 SR`) eliminate systematic spectral collapse during training?

## 5. What is the minimal 4-site wire budget for associative recall in GQA / MQA attention?

- **Setup:** Placing $(Q, K, V, O)$ at 4 sites gives a half-perimeter wire floor scaling with $\log_2(H_{kv} \cdot D)$ (`04_attention_routing.py`).
- **Open question:** Does the empirical phase transition where GQA associative recall breaks down follow a clean geometric scaling law in the 4-site wire budget vs. sequence length / number of stored facts?

## 6. Can triangle-attention / pair-track updates be analysed directly via 3-site equilateral wire costs?

- **Setup:** In AlphaFold3 / Boltz-style pair updates, $P_{ij}, P_{jk} \to P_{ik}$ sits directly on a 3-site triangle with channel width $C$, matching the classic unit-triangle configuration ($\text{half-perimeter} = 3/2$).
- **Open question:** When projecting a pair tensor down from channel width $C$ to a bottleneck $r < C$ before the triangle contraction, is there a sharp 3-way geometric error floor analogous to the bilinear SwiGLU floor?

## 7. Deriving a clean finite-dimensional "neural wire inequality" in the open

- **Goal:** Pick one concrete neural sub-block (e.g., a bilinear MLP with residual connection, or a single attention head with GQA sharing) and try to derive — and test numerically against this lab — a tight, elementary lower bound relating parameter/activation bit-budget to the achievable approximation error of a target multi-way map (such as $2\times 2$ matrix multiplication, 3-way XOR/parity, or associative recall).
