#!/usr/bin/env python3
"""Programmatic Markdown table renderer & receipt verifier for ZipSR-AdamW × Looped H-Net Smol v2 (Round 109).

Generates every Round 109 ZipSR v2 Markdown table directly from saved JSON receipts under
``results/`` with zero manual transcription, computing exact sample standard deviations (``ddof=1``)
and verifying air-gapped invariants (``ptxas_invocations == 0``, ``torch_imported == False``).

Usage:
    python render_tables.py
    python render_tables.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"


def _load(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return m, s


def _fmt(v: Any, spec: str = ".4f", default: str = "—") -> str:
    if v is None:
        return default
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(fv) or math.isinf(fv):
        return default
    return format(fv, spec)


def _fmt_pct(v: Any, spec: str = ".1f", default: str = "—") -> str:
    if v is None:
        return default
    try:
        fv = float(v) * 100.0
    except (TypeError, ValueError):
        return str(v)
    return f"{format(fv, spec)}%"


def render_exp0_v2(d: dict[str, Any]) -> str:
    lines = [
        f"### Table Z2-1: Exclusive RTX 5070 Ti Hardware Profile (`exp0_v2_hw_profile.json`, `depth_mode={d.get('depth_mode')}`, `act_grad={d.get('act_grad_dtype')}`, `flush_l2={d.get('flush_l2_mb')} MiB`)",
        "",
        "| Optimizer Arm (`19.90M` `looped_hnet1_smol_v3`) | Opt (`B/p`) | Opt (MiB) | Grads (MiB) | Slab (MiB) | Total VRAM (MiB) | Clip (`µs`, L) | Opt Cold-L2 (`µs`, L/PDL) | Speedup vs FP32 | Full Step (`ms`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arms = d.get("arms", {})
    fp32_opt = float(arms.get("adamw_fp32_master", {}).get("opt_only_cold_l2_us", 0.0) or 0.0)
    for ak, r in arms.items():
        opt_us = float(r["opt_only_cold_l2_us"])
        spd = fp32_opt / opt_us if (fp32_opt > 0 and opt_us > 0) else 1.0
        lines.append(
            f"| `{ak}` | `{r['optimizer_bytes_per_param']:.3f}` | `{r['opt_mib']:.2f}` | "
            f"`{r['grads_mib']:.2f}` | `{r['slab_mib']:.2f}` | `{r['total_static_vram_mib']:.2f}` | "
            f"`{r['clip_only_us']:.1f}` (`{r['clip_launches']}`) | "
            f"`{opt_us:.1f}` (`{r['optimizer_kernel_launches']}` / `{r['opt_graph_pdl_edges']}`) | "
            f"`{spd:.2f}×` | `{r['step_ms']:.2f}` |"
        )
    return "\n".join(lines)


def _render_multiseed_table(
    d: dict[str, Any],
    *,
    title: str,
    model_order: tuple[str, ...],
    arm_order: tuple[str, ...],
    show_decay: bool = False,
) -> str:
    runs = d.get("runs", {})
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs.values():
        grouped.setdefault((r["model"], r["arm"]), []).append(r)

    lines = [title, ""]
    if show_decay:
        lines.append(
            "| Model | Optimizer Arm (`n` seeds) | Opt (`B/p`) | `mixed_val` BPB (mean ± sd) | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | `flip2h` | Decay `4k → 5k` (`4750 → 5000`) | `Δ` vs FP32 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|")
    else:
        lines.append(
            "| Model | Optimizer Arm (`n` seeds) | Opt (`B/p`) | `mixed_val` BPB (mean ± sd) | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | Peak Ovf | `flip2h` | `Δ` vs FP32 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")

    for m in model_order:
        fp32_items = grouped.get((m, "adamw_fp32_master"), [])
        fp32_mean = (
            sum(float(r["eval"]["mixed_val"]["bpb"]) for r in fp32_items) / len(fp32_items)
            if fp32_items
            else None
        )
        seen_arms = [a for a in arm_order if (m, a) in grouped]
        extra_arms = sorted(a for (mm, a) in grouped if mm == m and a not in seen_arms)
        for idx, a in enumerate(seen_arms + extra_arms):
            items = sorted(grouped[(m, a)], key=lambda x: int(x.get("seed", 0)))
            n = len(items)
            mv_m, mv_s = _mean_std([float(x["eval"]["mixed_val"]["bpb"]) for x in items])
            fw_m, _ = _mean_std([float(x["eval"]["fineweb_val"]["bpb"]) for x in items if "fineweb_val" in x["eval"]])
            cd_m, _ = _mean_std([float(x["eval"]["nemotron_code_val"]["bpb"]) for x in items if "nemotron_code_val" in x["eval"]])
            wk_m, _ = _mean_std([float(x["eval"]["enwik8_val"]["bpb"]) for x in items if "enwik8_val" in x["eval"]])
            opt_bp = float(items[0]["vram"]["optimizer_bytes_per_param"])
            f_vals = [float(x["eval"]["mixed_val"]["F"]) for x in items if "F" in x["eval"]["mixed_val"]]
            ovf_vals = [float(x["final_overflow_frac_full_rows"]) for x in items if x.get("final_overflow_frac_full_rows") is not None]
            pk_vals = [float(x["peak_midrun_overflow_frac"]) for x in items if x.get("peak_midrun_overflow_frac") is not None]
            fl_vals = [
                float(x["router_flip_summary"]["mean_flip_rate_second_half"])
                for x in items
                if x.get("router_flip_summary")
            ]
            f_str = f"`{sum(f_vals)/len(f_vals):.4f}` / `{_fmt_pct(sum(ovf_vals)/len(ovf_vals), '.1f')}`" if f_vals and ovf_vals else "—"
            pk_str = f"`{_fmt_pct(sum(pk_vals)/len(pk_vals), '.1f')}`" if pk_vals else "—"
            fl_str = f"`{sum(fl_vals)/len(fl_vals):.4f}`" if fl_vals else "—"
            delta_s = f"`{mv_m - fp32_mean:+.4f}`" if fp32_mean is not None else "—"
            m_disp = f"`{m}`" if idx == 0 else ""

            if show_decay:
                d_4k: list[float] = []
                d_4750: list[float] = []
                for x in items:
                    lc = {int(p["step"]): float(p["bpb"]) for p in x.get("learning_curve", []) if "bpb" in p}
                    if 4000 in lc and 5000 in lc:
                        d_4k.append(lc[5000] - lc[4000])
                    if 4750 in lc and 5000 in lc:
                        d_4750.append(lc[5000] - lc[4750])
                dec_str = (
                    f"`{sum(d_4k)/len(d_4k):+.4f}` (`{sum(d_4750)/len(d_4750):+.4f}`)"
                    if d_4k and d_4750
                    else "—"
                )
                lines.append(
                    f"| {m_disp} | `{a}` (`n={n}`) | `{opt_bp:.3f}` | `{mv_m:.4f} ± {mv_s:.4f}` | "
                    f"`{_fmt(fw_m)}` | `{_fmt(cd_m)}` | `{_fmt(wk_m)}` | {f_str} | {fl_str} | {dec_str} | {delta_s} |"
                )
            else:
                lines.append(
                    f"| {m_disp} | `{a}` (`n={n}`) | `{opt_bp:.3f}` | `{mv_m:.4f} ± {mv_s:.4f}` | "
                    f"`{_fmt(fw_m)}` | `{_fmt(cd_m)}` | `{_fmt(wk_m)}` | {f_str} | {pk_str} | {fl_str} | {delta_s} |"
                )
    return "\n".join(lines)


def render_exp_a_v2(d: dict[str, Any]) -> str:
    return _render_multiseed_table(
        d,
        title=f"### Table Z2-2: Experiment A v2 — 3-Seed Router Precision & Cautious Exemption (`exp_a_v2_router_cautious.json`, `{d.get('steps')}` steps, `ddof=1`)",
        model_order=("looped_hnet1_smol_v3", "hnet1_smol"),
        arm_order=(
            "adamw_fp32_master",
            "adamw_fp32_2x_lr",
            "zipsr_bf16_sr_noeco",
            "zipsr_cautious_router_on",
            "zipsr_cautious_pt_router_exempt",
            "zipsr_cautious_bc_router_exempt",
        ),
        show_decay=False,
    )


def render_exp_b_v2(d: dict[str, Any]) -> str:
    return _render_multiseed_table(
        d,
        title=f"### Table Z2-3: Experiment B v2 — 3-Seed Shared-Weight Diffusion Floor (`exp_b_v2_diffusion_floor.json`, `{d.get('steps')}` steps, WSD `4k → 5k`, `ddof=1`)",
        model_order=("looped_bpe_smol", "looped_hnet1_smol_v3"),
        arm_order=(
            "adamw_fp32_master",
            "adamw_fp32_2x_lr",
            "zipsr_bf16_sr_noeco",
            "zipsr_bf16_int8_kahan",
            "zipsr_cautious_pt_router_exempt",
            "zipsr_cautious_kahan_pt_router_exempt",
        ),
        show_decay=True,
    )


def render_exp_c_v2(d: dict[str, Any]) -> str:
    lines = [
        f"### Table Z2-4: Experiment C v2 — Dual-Grad `SmolLM3-3B` Training VRAM Matrix (`exp_c_v2_vram_and_archprofile.json`, `act_grad={d.get('act_grad_dtype')}`)",
        "",
        "| `SmolLM3-3B` Variant | Optimizer | Unique Params | Opt (`B/p`) | Opt (GB) | Slab (GB) | Total FP32-Grads (GB) | Fits 5090 (FP32g)? | Total BF16-Grads (GB) | Fits 5090 (BF16g)? |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|",
    ]
    for r in d.get("vram_3b_matrix", []):
        lines.append(
            f"| `{r['variant']}` | `{r['optimizer']}` | `{r['unique_params']/1e9:.3f}B` | "
            f"`{r['optimizer_bytes_per_param']:.2f}` | `{r['opt_gb']:.2f}` | `{r['slab_gb']:.2f}` | "
            f"`{r['total_fp32_grads_gb']:.2f}` | {'**YES**' if r['fits_5090_fp32_grads'] else 'No'} | "
            f"`{r['total_bf16_grads_gb']:.2f}` | {'**YES**' if r['fits_5090_bf16_grads'] else 'No'} |"
        )
    ap_chk = d.get("official_archprofile_check", {})
    if ap_chk:
        lines.extend([
            "",
            (
                f"**Official BF16 `zipsr_adamw=={ap_chk.get('zipsr_version')}` `ArchProfile` Verification:** "
                f"`weights_bfloat16={ap_chk.get('weights_bfloat16')}`, `emb_state_fp32={ap_chk.get('emb_state_fp32')}`, "
                f"`router_fp32_protected={ap_chk.get('router_fp32_protected')}`, "
                f"`embed_fp32_and_cautious_exempt={ap_chk.get('embed_fp32_and_cautious_exempt')}`, "
                f"`core_4bit_cautious={ap_chk.get('core_4bit_cautious')}`, "
                f"`build_zipsr_adamw_accepts_profile_kwarg={ap_chk.get('build_zipsr_adamw_accepts_profile_kwarg')}`."
            ),
        ])
    return "\n".join(lines)


def render_modal_b200_v2(d: dict[str, Any]) -> str:
    usd = d.get("estimated_usd", d.get("modal_est_usd"))
    cost_s = f"${float(usd):.4f}" if usd is not None else "—"
    lines = [
        f"### Table Z2-5: Air-Gapped Modal B200 60M Long-Horizon ZipSR v2 × LHNS v3 (`modal_b200_r109_zipsr_v2.json`, `{cost_s}`, `BS={d.get('batch_size')}`, `steps={d.get('steps')}`, `ptxas={d.get('ptxas_invocations')}`, `torch={d.get('torch_imported')}`)",
        "",
        "| B200 `b200_60m` Arm (`32.29M`, `BS=16`) | Steps (`MB`) | Opt (`B/p`) | VRAM (MiB) | Opt Cold-L2 (`µs`, L) | Step Graph (`ms`) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | `flip2h` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for ak, r in d.get("arms", {}).items():
        ev = r["eval"]
        mv = ev["mixed_val"]
        ovf = r.get("final_overflow_frac_full_rows")
        lines.append(
            f"| `{ak}` | `{r['steps']}` (`{r['total_train_bytes']/1e6:.1f}M`) | `{r['optimizer_bytes_per_param']:.3f}` | "
            f"`{r['total_static_vram_mib']:.1f}` | `{r['opt_only_cold_l2_us']:.1f}` (`{r['optimizer_kernel_launches']}`) | "
            f"`{r['train_step_graph_ms']:.2f}` | `{mv['bpb']:.4f}` | `{ev['fineweb_val']['bpb']:.4f}` | "
            f"`{ev['nemotron_code_val']['bpb']:.4f}` | `{ev['enwik8_val']['bpb']:.4f}` | "
            f"`{mv['F']:.4f}` / `{_fmt_pct(ovf, '.1f')}` | `{r['mean_router_flip_rate_second_half']:.4f}` |"
        )
    return "\n".join(lines)


def verify_invariants() -> list[str]:
    errs: list[str] = []
    d_m = _load("modal_b200_r109_zipsr_v2.json")
    if d_m is not None and (int(d_m.get("ptxas_invocations", -1)) != 0 or bool(d_m.get("torch_imported", True))):
        errs.append(
            f"modal_b200_r109_zipsr_v2.json airgap failed: ptxas={d_m.get('ptxas_invocations')}, torch={d_m.get('torch_imported')}"
        )
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Render verified Round 109 ZipSR v2 tables from JSON receipts.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if any airgap/invariant check fails.")
    args = ap.parse_args()

    errs = verify_invariants()
    if errs:
        for e in errs:
            print(f"[ERROR] {e}")
        if args.check:
            return 1

    blocks: list[str] = []
    specs = [
        ("exp0_v2_hw_profile.json", render_exp0_v2),
        ("exp_a_v2_router_cautious.json", render_exp_a_v2),
        ("exp_b_v2_diffusion_floor.json", render_exp_b_v2),
        ("exp_c_v2_vram_and_archprofile.json", render_exp_c_v2),
        ("modal_b200_r109_zipsr_v2.json", render_modal_b200_v2),
    ]
    for fname, fn in specs:
        d = _load(fname)
        if d is not None:
            blocks.append(fn(d))
        else:
            blocks.append(f"<!-- PENDING RECEIPT: {fname} -->")

    print("\n\n".join(blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
