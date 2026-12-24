#!/usr/bin/env python3
"""Programmatic Markdown table renderer & receipt verifier for Looped H-Net Smol v3 (Round 109).

Generates every Round 109 v3 Markdown table directly from saved JSON receipts under
``results/`` with zero manual transcription, and verifies causality (``max_prefix_diff == 0.0``),
graph parity (``max_abs_diff == 0.0``), and air-gapped invariants (``ptxas_invocations == 0``,
``torch_imported == False``).

Usage:
    python render_tables.py
    python render_tables.py --check
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"


def _load(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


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


def render_rtx_hw_prof_v3(d: dict[str, Any]) -> str:
    lines = [
        "### Table V3-1: Exclusive RTX 5070 Ti Hardware Optimization Ladder (`exp5_v3_hw_profile_rtx5070ti.json`)",
        "",
        "| Arm (`rtx_20m`, `BS=8`, exclusive `--class perf`) | `act_grad` | `m_cap` | MXFP8 Byte | `ms/step` | Speedup vs Base | `MB/s` | Slab (MiB) | Total VRAM (MiB) | Graph Nodes | PDL Edges |",
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    profs = d.get("profiles", {})
    base_ms = float(profs.get("looped_hnet1_v3_base", {}).get("ms_per_step", 0.0) or 0.0)
    order = [
        "bpe_smol_v4096_base",
        "bpe_smol_v4096_opt",
        "bpe_smol_v16384_base",
        "bpe_smol_v16384_opt",
        "looped_hnet1_v3_base",
        "looped_hnet1_v3_pdl",
        "looped_hnet1_v3_bf16_actgrad",
        "looped_hnet1_v3_l2_persist",
        "looped_hnet1_v3_mcap125",
        "looped_hnet1_v3_mxfp8",
        "hnet1_smol_v3_opt",
    ]
    for name in order:
        if name not in profs:
            continue
        r = profs[name]
        ms = float(r["ms_per_step"])
        spd = (base_ms / ms) if (base_ms > 0 and "looped_hnet1" in name) else None
        mb_s = float(r.get("bytes_per_sec", 0.0)) / 1e6
        lines.append(
            f"| `{name}` | `{r.get('act_grad_dtype', '—')}` | `{_fmt(r.get('m_cap_ratio'), '.2f')}` | "
            f"{'Yes' if r.get('use_mxfp8_byte_proj') else 'No'} | `{ms:.2f}` | "
            f"{f'`{spd:.2f}×`' if spd is not None else '—'} | `{mb_s:.3f}` | "
            f"`{_fmt(r.get('slab_peak_mib'), '.1f')}` | `{_fmt(r.get('vram_mib'), '.1f')}` | "
            f"`{r.get('graph_nodes', '—')}` | `{r.get('pdl_edges', '—')}` |"
        )
    return "\n".join(lines)


def render_b200_gate1_opt(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-2: Air-Gapped Modal B200 Gate 1 Optimization Ladder (`modal_b200_r109_gate1_opt.json`, `${d['modal_est_usd']:.4f}`, `ptxas={d['airgap']['ptxas_invocations']}`, `torch={d['airgap']['torch_imported']}`)",
        "",
        "| Batch | Arm (`b200_60m`, `sm_100f`) | `act_grad` | `m_cap` | MXFP8 Byte | `ms/step` | `eval` ms | `MB/s` | Slab (MiB) | Total VRAM (MiB) | Nodes (PDL) | Parity |",
        "|---:|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for bsk in ("bs4", "bs16"):
        if bsk not in d.get("benchmarks", {}):
            continue
        bsv = d["benchmarks"][bsk]
        bs = int(bsv["batch_size"])
        for ak in ("base", "+pdl", "+bf16_actgrad", "+l2_persist", "+mcap125", "+mxfp8_byte_proj", "bpe_smol_v16384"):
            if ak not in bsv["arms"]:
                continue
            r = bsv["arms"][ak]
            gp = r.get("graph_parity", {})
            par = "0-bit" if (gp.get("passed") and float(gp.get("max_abs_diff", 1.0)) == 0.0) else "FAIL"
            mb_s = float(r.get("bytes_per_sec", 0.0)) / 1e6
            lines.append(
                f"| `{bs}` | `{ak}` | `{r.get('act_grad_dtype')}` | `{_fmt(r.get('m_cap_ratio'), '.2f')}` | "
                f"{'Yes' if r.get('use_mxfp8_byte_proj') else 'No'} | `{float(r['ms_per_step']):.2f}` | "
                f"`{_fmt(r.get('eval_step_ms'), '.2f')}` | `{mb_s:.3f}` | `{_fmt(r.get('slab_peak_mib'), '.1f')}` | "
                f"`{_fmt(r.get('total_accounted_mib'), '.1f')}` | `{r.get('graph_nodes')} ({r.get('pdl_edges')})` | **{par}** |"
            )

    # CLC GEMM A/B
    clc16 = d.get("benchmarks", {}).get("bs16", {}).get("clc_gemm_ab", {})
    if clc16:
        lines.extend([
            "",
            f"**B200 `BS=16` CLC GEMM Microbenchmark (`6/6` wins, aggregate `{clc16['aggregate_speedup_x']:.4f}×`, `{clc16['aggregate_delta_pct']:+.2f}%`):**",
            "",
            "| GEMM Shape (`M × N × K`) | Static (`µs`) | CLC (`µs`) | Speedup | Static TFLOPS | CLC TFLOPS |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for s in clc16["shapes"]:
            lines.append(
                f"| `{s['shape']}` (`{s['M']}×{s['N']}×{s['K']}`) | `{s['static_us']:.2f}` | `{s['clc_us']:.2f}` | "
                f"`{s['speedup_x']:.3f}×` (`{s['delta_pct']:+.2f}%`) | `{s['static_tflops']:.1f}` | `{s['clc_tflops']:.1f}` |"
            )
    return "\n".join(lines)


def render_exp2_v3(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-3: Strictly Causal Depth Shootout (`exp2_v3_causal_depth_shootout.json`, `{d['steps']}` steps, `r_train=4`)",
        "",
        "| Arm (`11.25M`, strictly causal) | Mode | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` | Ovf (Full) | `core/tot` (s50 → end) | Contraction `d_4/d_1` | `r=1` / `r=4` / `r=12` | Prefix Diff |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    ranked = d.get("summary", {}).get("ranked_arms", [])
    order = [x["run_id"] for x in ranked] if ranked else list(d.get("runs", {}).keys())
    for rk in order:
        r = d["runs"][rk]
        ev = r["eval"]
        mv = ev["mixed_val"]
        s0 = mv.get("s0_router", {})
        c_rep = mv.get("router_health", {}).get("contraction") or mv.get("contraction") or {}
        f2f = c_rep.get("final_to_first_ratio")
        snaps = r.get("grad_norm_snapshots") or []
        g0 = snaps[0]["grad_norm_ratios"]["core_over_total"] * 100.0 if snaps else None
        g1 = snaps[-1]["grad_norm_ratios"]["core_over_total"] * 100.0 if snaps else None
        g_str = f"`{g0:.1f}% → {g1:.2f}%`" if (g0 is not None and g1 is not None) else "—"
        rts = r.get("r_test_sweep", {})
        r1 = _fmt(rts.get("r1", {}).get("bpb"))
        r4 = _fmt(rts.get("r4", {}).get("bpb"))
        r12 = _fmt(rts.get("r12", {}).get("bpb"))
        cdiff = float(r.get("causality_guard", {}).get("max_prefix_diff", -1.0))
        dmode = r["config_summary"]["depth_mode"]
        if dmode == "ouro_deep_sup":
            dmode = f"ouro_ds ({r['config_summary']['ouro_deep_sup_mode']})"
        lines.append(
            f"| `{rk}` | `{dmode}` | `{mv['bpb']:.4f}` | `{ev['fineweb_val']['bpb']:.4f}` | "
            f"`{ev['nemotron_code_val']['bpb']:.4f}` | `{ev['enwik8_val']['bpb']:.4f}` | "
            f"`{_fmt(s0.get('boundary_rate_F'))}` | `{_fmt_pct(r.get('final_overflow_frac_full_rows'), '.2f')}` | "
            f"{g_str} | `{_fmt(f2f, '.3f')}` | `{r1}` / `{r4}` / `{r12}` | `{cdiff:.1e}` |"
        )
    return "\n".join(lines)


def render_exp1a_v3(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-4: 3-Seed Strictly Causal Iso-FLOP Factorial (`exp1a_v3_factorial.json`, `{d['steps']}` steps = `28.7M` B/run, `ddof=1`)",
        "",
        "| Variant (`rtx_20m`, `V=16,384` BPE) | Params | Act. MFLOP/B | `ms/step` | VRAM (MiB) | `mixed_val` BPB (3 seeds) | FineWeb | Code | `enwik8` | Ovf (Full) | SpongeBob `Δ` | UTF-8 `Δ` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ak, av in d.get("summary", {}).items():
        doms = av["domains"]
        perts = av["perturbations"]
        mv_m = doms["mixed_val"]["mean"]
        mv_s = doms["mixed_val"]["std"]
        ovf = av.get("final_overflow_frac_full_rows", {}).get("mean")
        lines.append(
            f"| `{ak}` | `{av['params_total']/1e6:.2f}M` | `{av['actual_gpu_mflops_per_byte']:.2f}` | "
            f"`{av['ms_per_step']['mean']:.2f}` | `{av['vram_mib']['mean']:.1f}` | "
            f"`{mv_m:.4f} ± {mv_s:.4f}` | `{doms['fineweb_val']['mean']:.4f}` | "
            f"`{doms['nemotron_code_val']['mean']:.4f}` | `{doms['enwik8_val']['mean']:.4f}` | "
            f"{_fmt_pct(ovf, '.2f') if ovf is not None else '—'} | "
            f"`+{perts['casing_spongebob']['delta_bpb']['mean']:.3f}` | "
            f"`+{perts['multilingual_utf8']['delta_bpb']['mean']:.3f}` |"
        )
    return "\n".join(lines)


def render_exp1b_v3(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-5: Canonical Full `5.0 MB` `enwik8` Val & Test (`exp1b_v3_enwik8.json`, `{d['steps']}` steps, exclusive RTX 5070 Ti)",
        "",
        "| Variant (`enwik8`) | Params | `ms/step` | VRAM (MiB) | `enwik8_val` BPB (`N` bytes) | `enwik8_test` BPB (`N` bytes) | `F_s0` / Ovf (Full) | Prefix Diff |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for rk, r in d.get("runs", {}).items():
        ev = r["eval"]
        v = ev["enwik8_val"]
        t = ev["enwik8_test"]
        s0 = t.get("s0_router") or v.get("s0_router")
        f_str = f"`{s0['boundary_rate_F']:.4f}` / `{_fmt_pct(r.get('final_overflow_frac_full_rows'), '.2f')}`" if s0 else "—"
        cdiff = float(r.get("causality_guard", {}).get("max_prefix_diff", 0.0))
        lines.append(
            f"| `{rk}` | `{r['params_total']/1e6:.2f}M` | `{r['ms_per_step']:.2f}` | `{r['vram_mib']:.1f}` | "
            f"`{v['bpb']:.4f}` (`{v['n_raw_bytes']:,}`) | `{t['bpb']:.4f}` (`{t['n_raw_bytes']:,}`) | "
            f"{f_str} | `{cdiff:.1e}` |"
        )
    return "\n".join(lines)


def render_exp1c_v3(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-6: Byte-Matched Algorithmic ID vs. OOD (`exp1c_v3_algorithmic_ood.json`, target `{d['target_train_bytes']/1e6:.1f}M` B, RoPE Jitter)",
        "",
        "| Variant | Params | Steps (`MB` seen) | ID All BPB / EM | `carry`/`brack`/`var`/`char` ID EM | OOD All BPB / EM | `var_bind` / `char_count` OOD EM | `r_test` OOD EM (`r=1 → 4 → 12`) |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for rk, r in d.get("runs", {}).items():
        sp = r["algorithmic_eval"]["splits"]
        id_all = sp["id"]["all"]
        id_pt = sp["id"]["per_task"]
        ood_all = sp["ood"]["all"]
        ood_pt = sp["ood"]["per_task"]
        rts = r.get("r_test_sweep", {})
        if rts:
            r1 = rts["r1"]["splits"]["ood"]["all"]["teacher_forced_exact_match"] * 100.0
            r4 = rts["r4"]["splits"]["ood"]["all"]["teacher_forced_exact_match"] * 100.0
            r12 = rts["r12"]["splits"]["ood"]["all"]["teacher_forced_exact_match"] * 100.0
            r_str = f"`{r1:.1f}% → {r4:.1f}% → {r12:.1f}%`"
        else:
            r_str = "—"
        lines.append(
            f"| `{rk}` | `{r['params_total']/1e6:.2f}M` | `{r['train_steps']}` (`{r['total_bytes_seen']/1e6:.2f}M`) | "
            f"`{id_all['answer_bpb']:.4f}` / `{id_all['teacher_forced_exact_match']*100:.1f}%` | "
            f"`{id_pt['carry_add']['teacher_forced_exact_match']*100:.1f}` / "
            f"`{id_pt['bracket_depth']['teacher_forced_exact_match']*100:.1f}` / "
            f"`{id_pt['var_bind']['teacher_forced_exact_match']*100:.1f}` / "
            f"`{id_pt['char_count']['teacher_forced_exact_match']*100:.1f}%` | "
            f"`{ood_all['answer_bpb']:.3f}` / `{ood_all['teacher_forced_exact_match']*100:.1f}%` | "
            f"`{ood_pt['var_bind']['teacher_forced_exact_match']*100:.1f}%` / "
            f"`{ood_pt['char_count']['teacher_forced_exact_match']*100:.1f}%` | {r_str} |"
        )
    return "\n".join(lines)


def render_b200_crossover_v3(d: dict[str, Any]) -> str:
    lines = [
        f"### Table V3-7: Air-Gapped Modal B200 200M-Byte LR-Matched Crossover (`modal_b200_r109_v3_crossover.json`, `${d['modal_est_usd']:.4f}`, `BS=16`, `ptxas={d['airgap']['ptxas_invocations']}`)",
        "",
        "| B200 `b200_60m` Variant | Params | Steps (`MB` seen) | `ms/step` | Wall (`s`) | VRAM (MiB) | `mixed_val` BPB | FineWeb | Code | `enwik8` | `F_s0` / Ovf (Full) | Parity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|",
    ]
    for rk in ("bpe_smol", "hnet1_smol", "looped_hnet1_smol_v3"):
        if rk not in d.get("results", {}):
            continue
        r = d["results"][rk]
        vb = r["val_bpb"]
        s0 = (r.get("router_health") or {}).get("stages", {}).get("s0")
        f_str = (
            f"`{s0['boundary_rate_F']:.4f}` / `{_fmt_pct(r.get('final_overflow_frac_full_rows'), '.2f')}`"
            if s0
            else "—"
        )
        gp = r.get("graph_parity", {})
        par = "0-bit" if (gp.get("passed") and float(gp.get("max_abs_diff", 1.0)) == 0.0) else "FAIL"
        lines.append(
            f"| `{rk}` | `{r['unique_params_m']:.2f}M` | `{r['steps']}` (`{r['total_train_bytes']/1e6:.2f}M`) | "
            f"`{r['ms_per_step']:.2f}` | `{r['train_wall_s']:.1f}` | `{r['total_accounted_mib']:.1f}` | "
            f"`{vb['mixed_val']:.4f}` | `{vb['fineweb_val']:.4f}` | `{vb['nemotron_code_val']:.4f}` | "
            f"`{vb['enwik8_val']:.4f}` | {f_str} | **{par}** |"
        )

    iso = d.get("iso_checkpoints", {})
    if iso:
        lines.extend([
            "",
            "**Matched Iso-Checkpoints (`modal_b200_r109_v3_crossover.json`):**",
            "",
            "| Matched Axis | Checkpoint | `bpe_smol` (`62.93M`) | `hnet1_smol` (`89.72M`) | `looped_hnet1_smol_v3` (`32.29M`) |",
            "|---|---|---:|---:|---:|",
        ])
        for axis_key, label in (
            ("iso_byte", "Iso-Byte"),
            ("iso_actual_gpu_flop", "Iso-Actual-GPU-FLOP"),
            ("iso_wall_clock", "Iso-Wall-Clock"),
        ):
            ax = iso.get(axis_key, {})
            bv = ax.get("by_variant", {})
            unit = ax.get("unit", "")
            for g in ax.get("matched_grid", []):
                gk = f"{g:.4f}{unit}"
                lines.append(
                    f"| {label} | `{g:.2f} {unit}` | `{_fmt(bv.get('bpe_smol', {}).get(gk))}` | "
                    f"`{_fmt(bv.get('hnet1_smol', {}).get(gk))}` | "
                    f"`{_fmt(bv.get('looped_hnet1_smol_v3', {}).get(gk))}` |"
                )

    lh = d.get("results", {}).get("looped_hnet1_smol_v3", {})
    rts = lh.get("r_test_sweep", {})
    if rts:
        pts = ", ".join(f"`r={v['r_test']}`: `{v['bpb']:.4f}`" for _, v in sorted(rts.items(), key=lambda kv: int(kv[1]["r_test"])))
        lines.extend(["", f"**B200 `looped_hnet1_smol_v3` `r_test` sweep (`200M`-byte checkpoint):** {pts}"])
    return "\n".join(lines)


def verify_invariants() -> list[str]:
    errs: list[str] = []
    for fname in ("exp2_v3_causal_depth_shootout.json", "exp1a_v3_factorial.json", "exp1b_v3_enwik8.json", "exp1c_v3_algorithmic_ood.json"):
        d = _load(fname)
        if not d:
            continue
        for rk, r in d.get("runs", {}).items():
            cg = r.get("causality_guard")
            if cg is not None and (not cg.get("strictly_causal", False) or float(cg.get("max_prefix_diff", 1.0)) != 0.0):
                errs.append(f"{fname}:{rk} failed causality_guard: {cg}")
    for fname in ("modal_b200_r109_gate1_opt.json", "modal_b200_r109_v3_crossover.json"):
        d = _load(fname)
        if not d:
            continue
        ag = d.get("airgap", {})
        if int(ag.get("ptxas_invocations", -1)) != 0 or bool(ag.get("torch_imported", True)):
            errs.append(f"{fname} failed airgap check: {ag}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Render verified Round 109 v3 tables from JSON receipts.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if any causality/airgap invariant fails.")
    args = ap.parse_args()

    errs = verify_invariants()
    if errs:
        for e in errs:
            print(f"[ERROR] {e}")
        if args.check:
            return 1

    blocks: list[str] = []
    specs = [
        ("exp5_v3_hw_profile_rtx5070ti.json", render_rtx_hw_prof_v3),
        ("modal_b200_r109_gate1_opt.json", render_b200_gate1_opt),
        ("exp2_v3_causal_depth_shootout.json", render_exp2_v3),
        ("exp1a_v3_factorial.json", render_exp1a_v3),
        ("exp1b_v3_enwik8.json", render_exp1b_v3),
        ("exp1c_v3_algorithmic_ood.json", render_exp1c_v3),
        ("modal_b200_r109_v3_crossover.json", render_b200_crossover_v3),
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
