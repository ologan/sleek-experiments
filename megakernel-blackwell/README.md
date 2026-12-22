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
