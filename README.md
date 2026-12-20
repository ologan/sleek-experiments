# Sleek Experiments

Reproducible GPU kernel and workload experiments built on [Sleek](https://github.com/ologan/sleek)
(`ologan-sleek`), verified end-to-end across desktop Blackwell (`sm_120a`, GeForce RTX 5070 Ti 16 GB)
and data-centre Blackwell (`sm_100f` / `sm_103f`, NVIDIA B200 and B300).

## Experiments

| Directory | Description | Targets verified |
|---|---|---|
| [`triangle-attention/`](triangle-attention/) | Zero-copy 5-D Triangle Attention (`cuequivariance_torch.triangle_attention` semantics) with zero-copy 5-D `score_bias`, zero-copy 5-D `key_mask`, fused FP32 L2 `dBias` backward, 16 GB OOM-boundary proof vs PyTorch SDPA, and live B200/B300 verification for pennies. | `sm_120a`, `sm_100f` (B200 & B300) |

## Requirements

- Core Sleek (`pip install ologan-sleek`) runs with zero PyTorch dependency.
- PyTorch is only needed if you want to run the side-by-side PyTorch SDPA memory/latency comparison.
- Cloud B200/B300 reproduction uses `modal` with a hard dollar budget cap (`--max-usd 0.50`).

## Licence

BSD 3-Clause — see [`LICENSE`](LICENSE).
