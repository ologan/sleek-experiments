#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""End-to-end CPU orchestrator for the 4-way PTX verifier cross-check & external audit suite.

Executes cleanly on CPU (``0`` GPU required, ``SLEEK_DSL_BLOCK=torch`` clean):

1. Exports Sleek's pure-PTX corpus across ``sm_100f``, ``sm_103f``, ``sm_120a``, and ``sm_107f``.
2. Probes availability (``available`` | ``not_installed``) for all five verifier adapters
   (``sleek-ptx``, ``SentryWard``, Meta ``lean_kernel_verify``, ``TensorLean``, ``Volta``) and
   sweeps every available verifier across the exported PTX artifacts.
3. Runs ``audit_external_ptx`` across built-in 2026 real bug-class regression fixtures plus any
   user-supplied external directories (``--inductor-cache``, ``--cutedsl-dir``,
   ``--kernelbench-dir``, ``--cubin-wheel``).
4. Writes unified JSON, Markdown, and OASIS SARIF 2.1.0 reports.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapters import (  # type: ignore[no-redef]
        ADAPTER_CLASSES,
        KernelArtifact,
        VerifierAdapter,
        build_adapters,
    )
    from audit_external_ptx import (  # type: ignore[no-redef]
        POLICY_URL,
        audit_paths,
        write_audit_outputs,
    )
    from export_sleek_corpus import (  # type: ignore[no-redef]
        DEFAULT_TARGETS,
        CorpusKernelSpec,
        export_sleek_corpus,
    )
else:
    from .adapters import ADAPTER_CLASSES, KernelArtifact, VerifierAdapter, build_adapters
    from .audit_external_ptx import POLICY_URL, audit_paths, write_audit_outputs
    from .export_sleek_corpus import DEFAULT_TARGETS, CorpusKernelSpec, export_sleek_corpus


def _summarize_adapter_results(name: str, avail: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"PASS": 0, "FAIL": 0, "UNSUPPORTED": 0, "TIMEOUT": 0}
    total_ms = 0.0
    for r in results:
        v = r["verdict"]
        if v in counts:
            counts[v] += 1
        total_ms += float(r["elapsed_ms"])
    return {
        "verifier": name,
        "display_name": avail["display_name"],
        "status": avail["status"],
        "version": avail["version"],
        "license": avail["license"],
        "repo_url": avail["repo_url"],
        "arxiv_id": avail["arxiv_id"],
        "kernels_checked": len(results),
        "pass": counts["PASS"],
        "fail": counts["FAIL"],
        "unsupported": counts["UNSUPPORTED"],
        "timeout": counts["TIMEOUT"],
        "total_elapsed_ms": round(total_ms, 3),
        "mean_elapsed_ms": round(total_ms / len(results), 3) if results else 0.0,
    }


def render_crosscheck_markdown(report: dict[str, Any]) -> str:
    """Render the multi-verifier cross-check summary and external audit report as Markdown."""
    corpus_sum = report["corpus"]["summary"]
    lines: list[str] = [
        "# Independent 4-Way PTX Verifier Cross-Check Report",
        "",
        f"- **Sleek version:** `{report['corpus']['sleek_version']}`",
        f"- **sleek-ptx version:** `{report['corpus']['sleek_ptx_version']}` "
        f"({report['corpus']['sleek_ptx_rule_count']} native rules)",
        f"- **Corpus SHA-256:** `{report['corpus']['corpus_sha256']}`",
        f"- **Targets:** {', '.join(f'`{t}`' for t in report['corpus']['targets'])}",
        f"- **Exported kernels:** {corpus_sum['total_exported']} "
        f"(architecturally skipped on inapplicable targets: {corpus_sum['total_target_unsupported']})",
        f"- **Findings policy:** [{POLICY_URL}]({POLICY_URL})",
        "",
        "## Verifier Availability & Cross-Check Matrix",
        "",
        "| Verifier | Licence | Status | Checked | PASS | FAIL | UNSUPPORTED | TIMEOUT | Total (ms) | Mean (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["verifier_matrix"]:
        lines.append(
            f"| **{row['display_name']}** | `{row['license']}` | `{row['status']}` | "
            f"{row['kernels_checked']} | {row['pass']} | {row['fail']} | {row['unsupported']} | "
            f"{row['timeout']} | {row['total_elapsed_ms']:.2f} | {row['mean_elapsed_ms']:.2f} |"
        )
    lines.append("")

    lines.extend([
        "## Sleek Pure-PTX Corpus Breakdown by Target",
        "",
        "| Target | Exported | Target Unsupported | PASS | VACUOUS | FAIL | Strict FAIL | Errors | Advice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for target, stats in corpus_sum["by_target"].items():
        lines.append(
            f"| `{target}` | {stats['exported']} | {stats['target_unsupported']} | "
            f"{stats['pass']} | {stats['vacuous']} | {stats['fail']} | {stats['strict_fail']} | "
            f"{stats['errors']} | {stats['advice']} |"
        )
    lines.append("")

    audit_sum = report["external_audit"]["summary"]
    lines.extend([
        "## External PTX & 2026 Bug-Class Regression Audit",
        "",
        f"- **External artifacts scanned:** {audit_sum['artifacts_scanned']} "
        f"(PASS={audit_sum['artifacts_pass']}, FAIL={audit_sum['artifacts_fail']}, "
        f"SKIPPED={audit_sum['artifacts_skipped']})",
        f"- **External blocking errors:** {audit_sum['artifact_errors']}",
        f"- **External non-blocking advice (remarks):** {audit_sum['artifact_advice']}",
        f"- **Built-in 2026 bug-class regression fixtures passed:** `{audit_sum['fixtures_all_passed']}`",
        "",
    ])
    return "\n".join(lines)


def run_crosscheck(
    out_dir: str | Path,
    *,
    targets: Sequence[str] = DEFAULT_TARGETS,
    specs: Sequence[CorpusKernelSpec] | None = None,
    adapters: Sequence[VerifierAdapter] | None = None,
    adapter_names: Sequence[str] | None = None,
    executables: Mapping[str, str | Path] | None = None,
    strict: bool = False,
    anti_hack: bool = False,
    max_stack: int = 0,
    timeout_s: float = 120.0,
    run_fixtures: bool = True,
    inductor_caches: Sequence[str | Path] = (),
    cutedsl_dirs: Sequence[str | Path] = (),
    kernelbench_dirs: Sequence[str | Path] = (),
    cubin_wheels: Sequence[str | Path] = (),
    extra_dirs: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Run the full CPU cross-check pipeline and write JSON/Markdown/SARIF artifacts."""
    root = Path(out_dir).resolve()
    corpus_dir = root / "corpus"
    audit_dir = root / "audit"
    root.mkdir(parents=True, exist_ok=True)

    # 1. Export Sleek's pure-PTX corpus.
    manifest = export_sleek_corpus(corpus_dir, targets=targets, specs=specs, strict=strict)
    artifacts = [KernelArtifact.from_manifest_record(corpus_dir, rec) for rec in manifest["kernels"]]

    # 2. Build & probe verifier adapters, then sweep every available verifier across exported kernels.
    adapter_list = (
        list(adapters)
        if adapters is not None
        else build_adapters(
            adapter_names,
            strict=strict,
            anti_hack=anti_hack,
            max_stack=max_stack,
            executables=executables,
        )
    )

    availability_map: dict[str, dict[str, Any]] = {}
    results_by_adapter: dict[str, list[dict[str, Any]]] = {}
    matrix_rows: list[dict[str, Any]] = []

    for adapter in adapter_list:
        avail = adapter.detect()
        avail_dict = avail.to_dict()
        availability_map[adapter.name] = avail_dict

        adapter_results: list[dict[str, Any]] = []
        if avail.status == "available":
            for art in artifacts:
                res = adapter.verify(art, timeout_s=timeout_s)
                adapter_results.append(res.to_dict(include_raw=False, include_sarif=False))
        results_by_adapter[adapter.name] = adapter_results
        matrix_rows.append(_summarize_adapter_results(adapter.name, avail_dict, adapter_results))

    # 3. External PTX audit + 2026 bug-class regression fixtures.
    scorecard = audit_paths(
        inductor_caches=inductor_caches,
        cutedsl_dirs=cutedsl_dirs,
        kernelbench_dirs=kernelbench_dirs,
        cubin_wheels=cubin_wheels,
        extra_dirs=extra_dirs,
        run_fixtures=run_fixtures,
        strict=strict,
        anti_hack=anti_hack,
        max_stack=max_stack,
    )
    audit_files = write_audit_outputs(scorecard, audit_dir)

    any_verifier_fail = any(row["fail"] > 0 for row in matrix_rows)
    any_audit_fail = scorecard["summary"]["artifacts_fail"] > 0
    fixtures_failed = scorecard["summary"]["fixtures_all_passed"] is False

    report: dict[str, Any] = {
        "schema": 1,
        "tool": "ptx-verifier-crosscheck.run_crosscheck",
        "ok": not (any_verifier_fail or any_audit_fail or fixtures_failed),
        "corpus": {
            "manifest_path": str(corpus_dir / "manifest.json"),
            "sarif_path": str(corpus_dir / "sleek_corpus.sarif.json"),
            "sleek_version": manifest["sleek_version"],
            "sleek_ptx_version": manifest["sleek_ptx_version"],
            "sleek_ptx_rule_count": manifest["sleek_ptx_rule_count"],
            "corpus_sha256": manifest["corpus_sha256"],
            "targets": manifest["targets"],
            "families": manifest["families"],
            "summary": manifest["summary"],
        },
        "availability": availability_map,
        "verifier_matrix": matrix_rows,
        "verifier_results": results_by_adapter,
        "external_audit": {
            "summary": scorecard["summary"],
            "files": {k: str(v) for k, v in audit_files.items()},
        },
    }

    report_json = root / "crosscheck_report.json"
    report_md = root / "crosscheck_report.md"
    report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_md.write_text(render_crosscheck_markdown(report), encoding="utf-8")
    report["report_json"] = str(report_json)
    report["report_markdown"] = str(report_md)
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_crosscheck",
        description="Run Sleek PTX corpus export + 4-way verifier cross-check + external 2026 bug-class audit on CPU.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("crosscheck_out"), help="Output directory for reports and PTX corpus")
    p.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS), help="PTX targets to export and check")
    p.add_argument(
        "--adapters",
        nargs="+",
        default=list(ADAPTER_CLASSES.keys()),
        choices=list(ADAPTER_CLASSES.keys()),
        help="Verifier adapters to probe and run",
    )
    p.add_argument("--strict", action="store_true", help="Escalate advice diagnostics to errors")
    p.add_argument("--anti-hack", action="store_true", help="Enable anti-reward-hacking PTX checks")
    p.add_argument("--max-stack", type=int, default=0, help="Maximum allowed local-memory stack bytes (default: 0)")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-kernel external verifier timeout in seconds")
    p.add_argument("--skip-fixtures", action="store_true", help="Skip built-in 2026 bug-class regression fixtures")
    p.add_argument("--inductor-cache", action="append", default=[], metavar="DIR", help="External TorchInductor/Helion cache directory")
    p.add_argument("--cutedsl-dir", action="append", default=[], metavar="DIR", help="External CuTe DSL / CUTLASS PTX directory")
    p.add_argument("--kernelbench-dir", action="append", default=[], metavar="DIR", help="External KernelBench / AI-kernel directory")
    p.add_argument("--cubin-wheel", action="append", default=[], metavar="PATH", help="External .whl archive or unpacked wheel directory")
    p.add_argument("--json", action="store_true", help="Print compact summary JSON to stdout")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_crosscheck(
        args.out_dir,
        targets=args.targets,
        adapter_names=args.adapters,
        strict=args.strict,
        anti_hack=args.anti_hack,
        max_stack=args.max_stack,
        timeout_s=args.timeout,
        run_fixtures=not args.skip_fixtures,
        inductor_caches=args.inductor_cache,
        cutedsl_dirs=args.cutedsl_dir,
        kernelbench_dirs=args.kernelbench_dir,
        cubin_wheels=args.cubin_wheel,
    )
    if args.json:
        print(json.dumps({
            "ok": report["ok"],
            "corpus_sha256": report["corpus"]["corpus_sha256"],
            "verifier_matrix": report["verifier_matrix"],
            "external_audit": report["external_audit"]["summary"],
            "report_json": report["report_json"],
            "report_markdown": report["report_markdown"],
        }, indent=2, sort_keys=True))
    else:
        print(f"[crosscheck] ok={report['ok']} corpus_sha256={report['corpus']['corpus_sha256'][:16]}")
        for row in report["verifier_matrix"]:
            print(
                f"  - {row['verifier']:18s} status={row['status']:13s} "
                f"checked={row['kernels_checked']:3d} pass={row['pass']:3d} fail={row['fail']:3d} "
                f"unsupported={row['unsupported']:3d} timeout={row['timeout']:3d} ({row['total_elapsed_ms']:.1f} ms)"
            )
        print(f"[crosscheck] report: {report['report_markdown']}")
    return 0 if report["ok"] else 1


__all__ = ["render_crosscheck_markdown", "run_crosscheck"]

if __name__ == "__main__":
    sys.exit(main())
