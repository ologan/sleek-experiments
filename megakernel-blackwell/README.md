# Peled-POR-Verified Persistent SM-Level Blackwell Decode Megakernel

Zero-PyTorch (`SLEEK_DSL_BLOCK=torch` clean), pure-PTX 8.8 (`0 B` stack spills across `sm_120a`,
`sm_100f`, and `sm_103f`) prototype of a **formally verified persistent SM-level task-queue decode
megakernel** built strictly on public `sleek.*` and `sleek_ptx` APIs.

Inspired by Stanford Hazy Research's *"Look Ma, No Bubbles!"* (`HazyResearch/Megakernels`) and
CMU/NVIDIA's OSDI 2026 **Mirage Persistent Kernel (MPK)** (`arXiv:2512.22219`), this prototype adds
what existing megakernel compilers lack: **CPU formal verification before GPU launch** (acyclicity,
event-count conservation, happens-before data-race freedom, bounded Peled Partial-Order Reduction,
and PTX `.gpu` acquire/release + `sleek_ptx` `fence_lint` auditing).

## Architecture

```
SmTaskGraph (Python IR)
  ├── Static Formal Verifier (CPU, $0.00):
  │     1. Co-residency & deterministic SM slice assignment
  │     2. Event-count conservation & unique finite producer set (|P(e)| == threshold)
  │     3. Combined intra-SM program-order + cross-SM event DAG acyclicity (cycle witness)
  │     4. Transitive happens-before memory-disjointness proof (WW & RW race freedom)
  │     5. Bounded Peled-POR (C0–C3 ample sets) deadlock/termination check
  │
  └── Flat GPU Lowering:
        task_descriptors: int32[num_tasks, 8]  (op, layer, start, count, wait_ev, wait_th, sig_ev, aux)
        sm_task_offsets:  int32[num_sms + 1]   (static per-SM CSR slices)
        event_thresholds: int32[num_events]    (exact barrier completion counts)
            │
            ▼
sleek_megakernel_decode (ONE Persistent Launch: grid=(num_sms, 1, 1), block=(256, 1, 1))
  ├── TASK_RMSNORM       : deterministic 8-warp CTA RMSNorm (layer 0 copies x_in -> x_out)
  ├── TASK_GEMV_QKV      : warp-per-row vectorized 2xBF16 QKV projection
  ├── TASK_ROPE_ATTN     : split-half RoPE + KV cache append (aux=0) & GQA online softmax (aux=1)
  ├── TASK_GEMV_O        : warp-per-row 2xBF16 O-projection + fused residual add
  ├── TASK_SWIGLU_MLP    : fused single-pass Gate+Up+SwiGLU (aux=0) & Down+residual (aux=1)
  ├── TASK_BARRIER_EVENT : inter-layer cross-SM synchronization barrier
  ├── Cross-SM Sync      : ld.acquire.gpu.global.s32 + bar.sync 0 / bar.sync 0 + atom.release.gpu.global.add.s32
  └── Epilogue Self-Reset: SM 0 waits for all SMs and zeroes event_counters -> 1-node CUDAGraph replay!
```

## CPU Preflight Verification Summary (`ptxas 13.5`, `$0.00`)

All kernels enforce `0 B` local-memory stack spills, `0` spill loads/stores, clean `sleek_ptx`
`fence_lint`, and passing memory-ordering audits across desktop and datacenter Blackwell:

| Kernel | `sm_120a` (RTX 5070 Ti) | `sm_100f` (B200) | `sm_103f` (B300) | Static Audit |
| :--- | :---: | :---: | :---: | :--- |
| `sleek_megakernel_decode` | 40 regs, `0 B` stack, 1,056 B SMEM | 48 regs, `0 B` stack, 1,056 B SMEM | 48 regs, `0 B` stack, 1,056 B SMEM | `fence_lint` clean + `.gpu` acq/rel & `bar.sync 0` PASS |
| `sleek_baseline_rmsnorm_pdl` | 24 regs, `0 B` stack | 24 regs, `0 B` stack | 24 regs, `0 B` stack | `SLK-PDL-001/002` PASS |
| `sleek_baseline_gemv_pdl` | 26 regs, `0 B` stack | 26 regs, `0 B` stack | 26 regs, `0 B` stack | `SLK-PDL-001/002` PASS |
| `sleek_baseline_kv_rope_pdl` | 23 regs, `0 B` stack | 23 regs, `0 B` stack | 23 regs, `0 B` stack | `SLK-PDL-001/002` PASS |
| `sleek_baseline_q_attn_pdl` | 30 regs, `0 B` stack | 30 regs, `0 B` stack | 30 regs, `0 B` stack | `SLK-PDL-001/002` PASS |
| `sleek_baseline_swiglu_up_pdl` | 32 regs, `0 B` stack | 30 regs, `0 B` stack | 30 regs, `0 B` stack | `SLK-PDL-001/002` PASS |

## Live RTX 5070 Ti (`sm_120a`, `70` SMs) Verification & A/B/C Benchmarks

Verified live on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `70` SMs, `seq_pos=31`, `flush_l2_mb=64`, `SLEEK_DSL_BLOCK=torch` zero-PyTorch — full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

- **0-Bit Parity Across All 3 Presets:** Single-launch persistent megakernel (`1`-node `CUDAGraph`, `0 B` replay allocs) matches the multi-kernel `CUDAGraph`+PDL baseline bit-for-bit (`rel_l2 = 0.0`, identical SHA-256) and agrees with the `float64` NumPy oracle (`rel_l2 = 0.0048..0.0134`).

| Preset (`seq_pos=31`) | Nodes (MK / PDL) | 0-Bit Parity & Oracle `rel_l2` | Eager MK vs PDL | `CUDAGraph` MK vs PDL | MK Eff. BW |
|---|---:|---|---:|---:|---:|
| **`tiny`** (4L, `1.21 MB`) | `1` vs `32` (`32×`) | **0-bit exact** (`0.0048`) | **`99.70 µs`** vs `429.86 µs` (**`4.31×`**) | `106.50 µs` vs `98.30 µs` (`0.923×`) | `11.40 GB/s` |
| **`smollm`** (8L, `56.8 MB`) | `1` vs `64` (`64×`) | **0-bit exact** (`0.0083`) | **`499.10 µs`** vs `874.45 µs` (**`1.75×`**) | `514.03 µs` vs `495.62 µs` (`0.964×`) | `110.57 GB/s` |
| **`llama1b`** (16L, `1.14 GB`) | `1` vs `128` (`128×`) | **0-bit exact** (`0.0134`) | `4,730.34 µs` vs `4,656.65 µs` (`0.984×`) | `4,752.38 µs` vs `4,660.22 µs` (`0.981×`) | `240.31 GB/s` |

> **Finding:** Eliminating `32–128` Python launches yields **`1.75×–4.31×`** eager-mode speedups for latency-bound models (`tiny`/`smollm`), while once captured in a `CUDAGraph`+PDL, Sleek's multi-kernel baseline matches or edges the persistent SM interpreter (`0.92×–0.98×`) with bit-identical outputs (`be89683d...`, `0ea3b313...`, `7bea014c...`).

## Files

- `task_graph.py` — `SmTaskGraph` IR, `DecodeModelConfig`, flat `int32[num_tasks, 8]` + `int32[num_events]` lowering, static deadlock/livelock, event conservation, memory-disjointness, and bounded Peled-POR verifier.
- `ptx_megakernel.py` — Pure-PTX 8.8 persistent megakernel interpreter (`sleek_megakernel_decode`), 5 PDL-enabled baseline kernels, static `.gpu` acquire/release auditor (`audit_megakernel_ptx`), and zero-PyTorch GPU runners (`MegakernelRunner`, `MultiKernelPdlRunner`).
- `oracle.py` — Independent pure-NumPy `float64` multi-layer GQA decode reference (`reference_decode_f64`) and flat-table CPU `SmTaskGraph` simulator (`simulate_compiled_task_graph_f64`) with randomized interleaving testing.
- `bench.py` — CPU preflight (`--preflight-only`) and live A/B/C benchmark harness (Eager Multi-Kernel vs Multi-Kernel `CUDAGraph`+PDL vs Single-Launch Persistent Megakernel).
- `run_modal.py` — Air-gapped portable `sm_100f` Modal B200/B300 runner (`--build-only`, `--dry-run`, `--local-dry-run`, `--run --max-usd 0.35`).
- `tests/test_megakernel_cpu.py` — Full zero-PyTorch CPU verification suite.

## Usage

### 1. Run CPU Test Suite & Static Preflight (`$0.00`, zero GPU, zero PyTorch)
```bash
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -q tests/test_megakernel_cpu.py
SLEEK_DSL_BLOCK=torch /data/agent/sleek/venvs/sleek-dev/bin/python bench.py --preflight-only
```

### 2. Local Blackwell RTX 5070 Ti Verification & A/B/C Benchmark (`$0.00`)
```bash
SLEEK_DSL_BLOCK=torch python bench.py --preset smollm --seq-pos 31 --reps 40 --json-out results_rtx5070ti.json
```

### 3. Air-Gapped Modal B200 / B300 Benchmark (Requires Budget Authorization)
```bash
SLEEK_DSL_BLOCK=torch python run_modal.py --build-only
SLEEK_DSL_BLOCK=torch python run_modal.py --dry-run
python run_modal.py --run --gpus B200 B300 --max-usd 0.35
```
