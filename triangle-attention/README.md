# Zero-Copy Triangle Attention on Blackwell

CuEquivariance-compatible 5-D Triangle Attention (`cuequivariance_torch.triangle_attention` semantics)
built in ~25 lines of [Sleek](https://github.com/ologan/sleek) (`ologan-sleek`), with:

- **Zero-copy 5-D `score_bias` `(B, 1, H, S, S)`** broadcast across axis `N` via integer divisor
  `sb_b_div = N` (`+0.0 MiB` extra VRAM).
- **Zero-copy 5-D `key_mask` `(B, N, 1, 1, S_kv)`** folded to `(B*N, S_kv)` `uint8` (`+0.0 MiB`
  bias expansion, exact `O = 0.0, LSE = -inf` with zero NaN on fully masked rows).
- **Fused zero-copy FP32 `dBias` backward** (`score_bias_grad=True`) inside Sleek's 3-kernel
  deterministic `tcgen05` backward on `sm_100f` / `sm_103f` (`red.global.add.f32`, `+0.0 MiB` extra
  VRAM, `0 B` local-memory stack spills, `dQ/dK/dV` bit-deterministic).
- **Zero-spill `D = 128` `BlockMask + score_bias + dBias` backward** (`0 B` local-memory stack,
  `fence_lint=pass`, bit-identical across B200 and B300).

## Quickstart

Requires `ologan-sleek >= 0.1.2` (or Sleek `dev` with `key_mask` and `score_bias_grad` support).

```bash
# 1. CPU-only algebraic & schedule inspection ($0.00, no GPU, no PyTorch):
python sleek_triangle_attention.py --explain-only

# 2. Pure torch-free GPU + CPU float64 oracle verification (works under SLEEK_DSL_BLOCK=torch):
SLEEK_DSL_BLOCK=torch python sleek_triangle_attention.py --torch-free

# 3. Local Blackwell GPU OOM-boundary benchmark vs PyTorch SDPA (both 5-D bias + 5-D mask):
python sleek_triangle_attention.py

# 4. CPU-only offline build + 0 B-spill preflight of the portable sm_100f bundle ($0.00):
python run_modal_b200_b300.py --build-only

# 5. Live verification & CUDA-graph timing on Modal B200 & B300 (~$0.07 total, hard $0.50 cap):
python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
```

## Verified Results: RTX 5070 Ti 16 GB (`sm_120a`) vs PyTorch SDPA

Measured with both 5-D `bias (B, 1, H, S, S)` (FP32) and ragged 5-D `mask (B, N, 1, 1, S)` (bool),
against exact FP32 SDPA reference (`regs=248`, `stack_bytes=0`, `fence_lint=pass`, all-masked row
verified `O == 0.0, LSE == -inf`; full JSON in [`results_rtx5070ti.json`](results_rtx5070ti.json)):

| Shape `(B, N, H, S, D)` | Unexpanded `bias` | PyTorch SDPA Extra VRAM (BF16) | Sleek Extra VRAM | Sleek Total VRAM | Sleek Latency | PyTorch SDPA Latency | Speedup | `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 32, 4, 256, 64)` | `1.0 MiB` | `+20.0 MiB` | **`+0.0 MiB`** | `17.1 MiB` | `229.8 us` | `163.1 us` | `0.71x` | `2.36e-3` |
| `(1, 64, 4, 512, 64)` | `4.0 MiB` | `+144.0 MiB` | **`+0.0 MiB`** | `68.5 MiB` | `791.7 us` | `1,252.7 us` | **`1.58x`** | `2.32e-3` |
| `(1, 128, 4, 512, 64)` | `4.0 MiB` | `+288.0 MiB` | **`+0.0 MiB`** | `133.1 MiB` | `1,425.8 us` | `2,478.4 us` | **`1.74x`** | `2.41e-3` |
| `(1, 256, 4, 512, 64)` | `4.0 MiB` | `+576.0 MiB` | **`+0.0 MiB`** | `262.1 MiB` | `2,702.0 us` | `4,877.2 us` | **`1.81x`** | `2.42e-3` |
| `(1, 512, 4, 512, 64)` | `4.0 MiB` | `+1,152.0 MiB` | **`+0.0 MiB`** | `520.2 MiB` | `5,243.7 us` | `9,701.7 us` | **`1.85x`** | `2.36e-3` |
| `(1, 64, 4, 1024, 64)` | `16.0 MiB` | `+544.0 MiB` | **`+0.0 MiB`** | `145.1 MiB` | `2,562.5 us` | `4,428.3 us` | **`1.73x`** | `2.41e-3` |
| `(1, 256, 4, 1024, 64)` | `16.0 MiB` | `+2,176.0 MiB` | **`+0.0 MiB`** | `532.2 MiB` | `9,793.9 us` | `17,439.5 us` | **`1.78x`** | `2.37e-3` |
| `(1, 512, 4, 1024, 64)` | `16.0 MiB` | `+4,352.0 MiB` | **`+0.0 MiB`** | `1,048.5 MiB` | `19,443.2 us` | `34,987.9 us` | **`1.80x`** | `2.38e-3` |
| `(1, 256, 4, 2048, 64)` | `64.0 MiB` | `+8,448.0 MiB` | **`+0.0 MiB`** | `1,096.5 MiB` | `68,656.2 us` | `76,982.2 us` | **`1.12x`** | `2.37e-3` |
| `(1, 512, 4, 2048, 64)` | `64.0 MiB` | **OOM** (`16,384 MiB` BF16) | **`+0.0 MiB`** | **`2,129.0 MiB`** | **`137,930.6 us`** | **OOM** | -- | `2.36e-3` |

## Verified Results: Live Modal B200 & B300 (`sm_100f`, Same Binary)

One `sm_100f` bundle compiled on local CPU (`$0.00`) and executed unchanged on Modal B200 (`$0.0337`,
`16.05 s` client wall / `2.22 s` remote wall) and Modal B300 SXM6 AC (`$0.0376`, `15.04 s` client wall
/ `2.26 s` remote wall) -- **`$0.0713` total** across both server Blackwell generations
([`results_modal_b200.json`](results_modal_b200.json),
[`results_modal_b300.json`](results_modal_b300.json)):

| Pipeline | GPU | Forward | 3-Kernel Backward | Combined (CUDA Graph) | `dBias` `rel_l2` | `STACK` (all 4 stages) |
|---|---|---:|---:|---:|---:|---:|
| `tri_attn_5d_km_dbias_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B200** | `339.0 us` | `229.7 us` (`+45.2 us` for `dBias`) | `560.4 us` | `1.87e-4` | **`0 B`** |
| `tri_attn_5d_km_dbias_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B300** | `324.8 us` | `221.2 us` (`+43.3 us` for `dBias`) | `537.5 us` | `1.87e-4` | **`0 B`** |
| `tri_attn_5d_km_nobgrad_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B200** | `339.7 us` | `184.5 us` | `515.3 us` | -- | **`0 B`** |
| `tri_attn_5d_km_nobgrad_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B300** | `324.6 us` | `177.9 us` | `493.9 us` | -- | **`0 B`** |
| `flex_d128_bm_sb_dbias_2cta` (`B=2, Hq=8, Hkv=2, S=1024, D=128`) | **NVIDIA B200** | `222.8 us` | `194.0 us` | `409.6 us` | `6.65e-4` | **`0 B`** |
| `flex_d128_bm_sb_dbias_2cta` (`B=2, Hq=8, Hkv=2, S=1024, D=128`) | **NVIDIA B300** | `217.0 us` | `186.4 us` | `397.2 us` | `6.65e-4` | **`0 B`** |

- `o`, `lse`, `dq`, `dk`, and `dv` digests are **bit-identical** between B200 and B300 across all
  three pipelines (and `d_score_bias` is bit-identical on `flex_d128_bm_sb_dbias_2cta` where
  `sb_b_div = 1`).

## Acknowledgements

Thank you to [Javier Burroni](https://jburroni.github.io)
([@JavierBurroni](https://x.com/JavierBurroni)), who suggested this experiment.
