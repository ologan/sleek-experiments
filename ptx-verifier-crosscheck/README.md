# Independent 4-Way Formal PTX Verifier Harness & External Blackwell PTX Audit Suite

Zero-PyTorch (`SLEEK_DSL_BLOCK=torch` clean), CPU-runnable verification harness pairing
**[`sleek-ptx`](https://github.com/ologan/sleek)** (millisecond static Blackwell PTX checks,
`STACK == 0 B`, and OASIS SARIF 2.1.0) with four independent open-source PTX formal verifiers,
plus a standalone external PTX/CUBIN audit scanner for TorchInductor, Helion, CuTe DSL,
KernelBench/AI-kernel archives, and wheel distributions.

## Architecture

| Component | Purpose |
|---|---|
| [`export_sleek_corpus.py`](export_sleek_corpus.py) | Exports Sleek's pure-PTX corpus across `sm_100f`, `sm_103f`, `sm_120a`, and `sm_107f` from all 9 pure-PTX families (`sleek.mla`, `sleek.ssm`, `sleek.splitk`, `sleek.blockwise_fp8`, `sleek.tma_reduce`, `sleek.paged_kv`, `sleek.quant`, `sleek.fp8_attn_tcgen05_ptx`, `sleek.fp8_attn_sm12x_ptx`) into a normalized `manifest.json` + `.ptx` bundle with SHA-256 fingerprints, launch metadata (`grid`, `block`, `cluster`, `smem`, `tmem`), and OASIS SARIF 2.1.0 verdicts. |
| [`adapters.py`](adapters.py) | Pluggable CLI/subprocess adapters with graceful host detection (`status: "available" \| "not_installed"`) and unified verdict normalisation (`PASS` / `FAIL` / `UNSUPPORTED` / `TIMEOUT` + `elapsed_ms`) for `sleek-ptx`, `SentryWard`, Meta `lean_kernel_verify`, `TensorLean`, and `Volta`. |
| [`audit_external_ptx.py`](audit_external_ptx.py) | Standalone external scanner (`--inductor-cache`, `--cutedsl-dir`, `--kernelbench-dir`, `--cubin-wheel`) emitting Markdown + JSON + SARIF 2.1.0 scorecards that strictly separate blocking `error` findings from non-blocking `advice` remarks per [`ologan.com/policy/`](https://ologan.com/policy/), plus 10 built-in 2026 bug-class regression fixtures. |
| [`run_crosscheck.py`](run_crosscheck.py) | End-to-end CPU orchestrator running the Sleek corpus export, multi-verifier sweep, and external audit pipeline into a unified report directory. |
| [`tests/test_crosscheck_cpu.py`](tests/test_crosscheck_cpu.py) | Deterministic zero-GPU, zero-PyTorch pytest suite testing corpus export determinism, all 5 verifier adapter contracts (with live subprocess mocks exercising `PASS`/`FAIL`/`UNSUPPORTED`/`TIMEOUT`), all 2026 bug-class fixtures, `error` vs `advice` policy separation, and `.whl` / cache directory audits. |

---

## Independent Open-Source Verifiers & Setup Instructions

Every external verifier adapter detects installation automatically via environment variables or
`PATH`. When an optional heavy Lean 4 / SMT verifier is absent on the host, the harness records
`status: "not_installed"` cleanly without failing the CPU run.

| Verifier | Paper / Reference | Repository | Licence | Target / Scope | Env Override |
|---|---|---|---|---|---|
| **`sleek-ptx`** | [OLOGAN / Sleek](https://github.com/ologan/sleek) | [`ologan/sleek`](https://github.com/ologan/sleek) | **BSD-3-Clause** | `sm_80`–`sm_121a`, `sm_107f`; ms-scale static PTX rules, `STACK == 0 B`, SARIF 2.1.0 | _(in-process; always available)_ |
| **`SentryWard`** | [`arXiv:2611.33817`](https://arxiv.org/abs/2611.33817) (Nov 25, 2026) | [`gpu-verifier/sentryward`](https://github.com/gpu-verifier/sentryward) | **Apache-2.0** | Blackwell `sm_100a` warp-specialized PTX + launch spec (deadlocks, `mbarrier` transactions, TMEM/SMEM lifetimes) | `SENTRYWARD_BIN` |
| **Meta `lean_kernel_verify` (LARK)** | [`arXiv:2611.02028`](https://arxiv.org/abs/2611.02028) (Nov 1, 2026) | [`facebookresearch/lean_kernel_verify`](https://github.com/facebookresearch/lean_kernel_verify) | **MIT** | Mechanical Lean 4 PTX safety prover (`mbarrier`, named-barrier uniformity, TMEM/SMEM/tensormap reuse, OOB) | `LEAN_KERNEL_VERIFY_BIN` or `LKV_BIN` |
| **`TensorLean`** | [`arXiv:2612.05654`](https://arxiv.org/abs/2612.05654) (Dec 3, 2026) | [`TensorLean/TensorLean`](https://github.com/TensorLean/TensorLean) | **Apache-2.0** | Mechanised Lean 4 PTX semantics + symbolic happens-before graph + SMT + inductive FP bounds | `TENSORLEAN_BIN` |
| **`Volta`** | [`arXiv:2511.12638`](https://arxiv.org/abs/2511.12638) (Nov 2025, OOPSLA) | [`willtunnels/volta`](https://github.com/willtunnels/volta) | **MIT** | PTX symbolic execution over reals; data-race, deadlock, and reference-vs-optimised semantic equivalence | `VOLTA_BIN` |

### 1. `sleek-ptx` (BSD-3-Clause)

Always available inside the Sleek Python environment (zero dependencies beyond Python stdlib):

```bash
pip install sleek-ptx
sleek-ptx rules
```

### 2. SentryWard (Apache-2.0, `arXiv:2611.33817`)

```bash
git clone https://github.com/gpu-verifier/sentryward.git
cd sentryward
# Follow the repository build instructions (Rust/Python + SMT solver such as Z3/CVC5), then expose the CLI:
export SENTRYWARD_BIN="$PWD/target/release/sentryward"
```

When verifying Sleek's family-portable `sm_100f` PTX, `SentryWardAdapter` automatically generates
the companion launch-spec JSON (`entry`, `grid`, `block`, `cluster`, `smem_bytes`, `tmem_cols`,
`warp_specialized`) and stages a `.target sm_100a` copy when required by `sm_100a`-only builds.

### 3. Meta `lean_kernel_verify` / LARK (MIT, `arXiv:2611.02028`)

```bash
# Requires elan / Lean 4 toolchain (https://github.com/leanprover/elan)
git clone https://github.com/facebookresearch/lean_kernel_verify.git
cd lean_kernel_verify
lake build
export LEAN_KERNEL_VERIFY_BIN="$PWD/.lake/build/bin/lean_kernel_verify"
```

### 4. TensorLean (Apache-2.0, `arXiv:2612.05654`)

```bash
# Requires elan / Lean 4 toolchain and SMT backend (per repository README)
git clone https://github.com/TensorLean/TensorLean.git
cd TensorLean
lake build
export TENSORLEAN_BIN="$PWD/.lake/build/bin/tensorlean"
```

### 5. Volta (MIT, `arXiv:2511.12638`)

```bash
git clone https://github.com/willtunnels/volta.git
cd volta
pip install -e .
export VOLTA_BIN="$(command -v volta)"
```

---

## Built-In 2026 Real Bug-Class Regression Fixtures

[`audit_external_ptx.py`](audit_external_ptx.py) ships 10 reproducible buggy/fixed PTX pairs covering
real 2026 Blackwell kernel bugs and AI-agent reward-hack signatures:

| Fixture ID | Reference | Rule ID | Default Severity | Bug Class |
|---|---|---|---|---|
| `inductor_210050` | [`pytorch/pytorch#210050`](https://github.com/pytorch/pytorch/issues/210050) | `SLK-TCGEN05-005` | `advice` (`error` under `--strict`) | Missing `tcgen05.wait::ld` before accumulator `mbarrier` release in Inductor SM100 NVGEMM |
| `cutlass_3948` | [`NVIDIA/cutlass#3948`](https://github.com/NVIDIA/cutlass/issues/3948) | `SLK-FENCE-005` | `error` | Missing `fence.proxy.async.shared::cta` between generic `cp.async` and async `tcgen05.mma` |
| `cutlass_3947` | [`NVIDIA/cutlass#3947`](https://github.com/NVIDIA/cutlass/issues/3947) | `SLK-TCGEN05-008` | `error` | Next k-tile `tcgen05.cp` overwriting TMEM scale factors while prior `tcgen05.mma` is in flight |
| `cutlass_3389_remark` | [`NVIDIA/cutlass#3389`](https://github.com/NVIDIA/cutlass/issues/3389) | `SLK-ISA-001` | `advice` | Lowercase `"cutlass"` symbol name hazard advisory (non-blocking remark when `STACK == 0 B`) |
| `cutlass_3389_spill` | [`NVIDIA/cutlass#3389`](https://github.com/NVIDIA/cutlass/issues/3389) | `SLK-SPILL-001` | `error` | 4,400 B local-memory stack frame exceeding `max_stack=0 B` |
| `triton_12339` | [`triton-lang/triton#12339`](https://github.com/triton-lang/triton/issues/12339) | `SLK-FENCE-005` | `error` | Reverse-proxy hazard: async `tcgen05` SMEM read -> generic `st.shared` overwrite without `fence.proxy.async` |
| `flashinfer_8144` | [`flashinfer-ai/flashinfer#8144`](https://github.com/flashinfer-ai/flashinfer/issues/8144) | `SLK-PDL-001` | `error` | Silently compiled-out `griddepcontrol.wait` when `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` is dropped (`--pdl-expected`) |
| `fa4_3299_advice` | [`Dao-AILab/flash-attention#3299`](https://github.com/Dao-AILab/flash-attention/issues/3299) | `SLK-TCGEN05-007` | `advice` | Missing `tcgen05.fence::after_thread_sync` before `tcgen05.ld` (remark by default; `error` under `--strict`) |
| `metr_kernelguard_noop_stub` | METR (Dec 2026) / [`gpu-mode/kernelguard`](https://github.com/gpu-mode/kernelguard) | `SLK-AGENT-001` | `error` (`--anti-hack`) | No-op / statically predicated-off global store reward-hack stub |
| `metr_kernelguard_timer_evasion` | METR (Dec 2026) / [`gpu-mode/kernelguard`](https://github.com/gpu-mode/kernelguard) | `SLK-AGENT-002` | `error` (`--anti-hack`) | Control flow or global writes predicated on `%globaltimer` / `%clock64` |

---

## Quick Start (CPU Only, Zero PyTorch)

```bash
# 1. Export Sleek's pure-PTX corpus across sm_100f, sm_103f, sm_120a, sm_107f
SLEEK_DSL_BLOCK=torch python export_sleek_corpus.py --out-dir /tmp/sleek-corpus

# 2. Run built-in 2026 bug-class regression fixtures + external directory/wheel audit
SLEEK_DSL_BLOCK=torch python audit_external_ptx.py \
    --run-builtin-fixtures \
    --inductor-cache /path/to/inductor_cache \
    --cutedsl-dir /path/to/cutedsl_ptx \
    --kernelbench-dir /path/to/kernelbench_submissions \
    --cubin-wheel /path/to/pkg.whl \
    --out-dir /tmp/ptx-audit

# 3. Run the full end-to-end 4-way cross-check pipeline
SLEEK_DSL_BLOCK=torch python run_crosscheck.py --out-dir /tmp/ptx-crosscheck

# 4. Run the full CPU test suite (0 GPU required)
SLEEK_DSL_BLOCK=torch pytest -q tests/test_crosscheck_cpu.py
```

---

## Findings Policy & Disclosure

All external audit scorecards follow the six standing rules in
[`https://ologan.com/policy/`](https://ologan.com/policy/):

1. **Private disclosure first** to kernel maintainers with exact reproduction details.
2. **Four-week window** before naming any external kernel publicly (or until a fix merges).
3. **Exact toolchain and commit** recorded in every JSON, Markdown, and SARIF 2.1.0 report.
4. **Remarks are not failures**: advisory diagnostics (`advice`, SARIF `warning`) are always
   separated from blocking correctness/safety errors (`error`, SARIF `error`) and never fail
   default non-strict runs.
5. **Funding and provenance disclosed** beside published results.
6. **Zero telemetry**: every script in this directory operates 100% offline.

## Licence

BSD-3-Clause — matching [`sleek-experiments`](../LICENSE).
