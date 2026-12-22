# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only verification suite for ``ptx-verifier-crosscheck`` (0 GPU, zero PyTorch)."""
from __future__ import annotations

import hashlib
import json
import stat
import sys
import zipfile
from pathlib import Path

import pytest

_PKG_DIR = Path(__file__).resolve().parent.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import adapters  # noqa: E402
import audit_external_ptx  # noqa: E402
import export_sleek_corpus  # noqa: E402
import run_crosscheck  # noqa: E402

_EXPECTED_FAMILIES = {
    "sleek.mla",
    "sleek.ssm",
    "sleek.splitk",
    "sleek.blockwise_fp8",
    "sleek.tma_reduce",
    "sleek.paged_kv",
    "sleek.quant",
    "sleek.fp8_attn_tcgen05_ptx",
    "sleek.fp8_attn_sm12x_ptx",
}

_MOCK_VERIFIER_SCRIPT = """\
#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]
if "--version" in args:
    print("mock-verifier 0.9.0-test")
    sys.exit(0)

mode = os.environ.get("MOCK_VERIFIER_MODE", "PASS").upper()
if mode == "TIMEOUT":
    time.sleep(2.5)
    print(json.dumps({"verdict": "PASS"}))
    sys.exit(0)

# Inspect optional --launch-spec / --ptx / --reference flags to assert adapter plumbing.
extra = {"argv": args}
if "--launch-spec" in args:
    spec_path = Path(args[args.index("--launch-spec") + 1])
    extra["launch_spec_loaded"] = json.loads(spec_path.read_text(encoding="utf-8"))
if "--ptx" in args:
    ptx_path = Path(args[args.index("--ptx") + 1])
    txt = ptx_path.read_text(encoding="utf-8")
    extra["ptx_has_sm100a"] = ".target sm_100a" in txt
if "--reference" in args:
    extra["has_reference"] = True

if mode == "PASS":
    print(json.dumps({"verdict": "VERIFIED", "summary": "mock proof complete", "mode": "mock", "extra": extra}))
    sys.exit(0)
if mode == "FAIL":
    print(json.dumps({
        "verdict": "COUNTEREXAMPLE",
        "summary": "mock race found",
        "diagnostics": [{"severity": "error", "message": "mock mbarrier race"}],
    }))
    sys.exit(1)
if mode == "UNSUPPORTED":
    print(json.dumps({"verdict": "UNSUPPORTED", "summary": "unsupported instruction"}))
    sys.exit(2)
print("UNKNOWN")
sys.exit(3)
"""


def _write_mock_executable(tmp_path: Path, name: str = "mock_verifier") -> Path:
    script = tmp_path / name
    script.write_text(_MOCK_VERIFIER_SCRIPT, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Core Invariant
# ---------------------------------------------------------------------------


def test_zero_pytorch_imported() -> None:
    """Harness core must remain strictly zero-PyTorch (SLEEK_DSL_BLOCK=torch clean)."""
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Sleek Pure-PTX Corpus Export & Full Live sleek-ptx Sweep
# ---------------------------------------------------------------------------


def test_export_sleek_corpus_all_families_targets_and_determinism(tmp_path: Path) -> None:
    """Export all 9 Sleek PTX families across sm_100f/sm_103f/sm_120a/sm_107f and verify determinism."""
    out_a = tmp_path / "corpus_a"
    out_b = tmp_path / "corpus_b"

    manifest_a = export_sleek_corpus.export_sleek_corpus(out_a)
    manifest_b = export_sleek_corpus.export_sleek_corpus(out_b)

    # All 9 required families & all 4 targets present.
    assert set(manifest_a["families"]) == _EXPECTED_FAMILIES
    assert tuple(manifest_a["targets"]) == ("sm_100f", "sm_103f", "sm_120a", "sm_107f")

    # Byte-for-byte deterministic corpus fingerprint across independent exports.
    assert manifest_a["corpus_sha256"] == manifest_b["corpus_sha256"]
    assert len(manifest_a["corpus_sha256"]) == 64

    summary = manifest_a["summary"]
    assert summary["total_exported"] > 100
    assert summary["total_fail"] == 0
    assert summary["total_errors"] == 0

    # tcgen05 kernels are cleanly marked target_unsupported on sm_120a while passing on sm_100f/103f/107f.
    skipped_120 = [s for s in manifest_a["skipped"] if s["target"] == "sm_120a"]
    assert len(skipped_120) == 4
    assert all(s["status"] == "target_unsupported" for s in skipped_120)
    for dt_target in ("sm_100f", "sm_103f", "sm_107f"):
        assert summary["by_target"][dt_target]["target_unsupported"] == 0
        assert summary["by_target"][dt_target]["fail"] == 0

    # Validate manifest.json, SHA-256 fingerprints, launch metadata, and SARIF 2.1.0 on disk.
    manifest_disk = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["corpus_sha256"] == manifest_a["corpus_sha256"]

    sarif_disk = json.loads((out_a / "sleek_corpus.sarif.json").read_text(encoding="utf-8"))
    assert sarif_disk["version"] == "2.1.0"
    assert len(sarif_disk["runs"]) == 1
    # Zero error-level SARIF results across the entire Sleek pure-PTX corpus.
    assert [r for r in sarif_disk["runs"][0]["results"] if r.get("level") == "error"] == []

    # Spot-check every exported record's file hash, launch metadata, and zero supplementary audit errors.
    for rec in manifest_a["kernels"]:
        ptx_file = out_a / rec["ptx_relpath"]
        assert ptx_file.is_file()
        raw_bytes = ptx_file.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == rec["sha256"]
        assert rec["fingerprint"]["hash_norm"] is not None
        assert rec["fingerprint"]["hash_bag"] is not None

        lm = rec["launch_metadata"]
        assert len(lm["grid"]) == 3 and len(lm["block"]) == 3 and len(lm["cluster"]) == 3
        assert lm["threads_per_cta"] > 0
        assert lm["total_smem_bytes"] >= lm["static_smem_bytes"]

        # Verify supplementary 2026 rules + anti-hack have ZERO false-positive errors on real Sleek kernels.
        audit_res = audit_external_ptx.audit_ptx_text(
            raw_bytes.decode("utf-8"),
            source_file=rec["ptx_relpath"],
            strict=False,
            anti_hack=True,
            max_stack=0,
        )
        assert audit_res["error_count"] == 0, f"Unexpected audit error on {rec['target']}/{rec['kernel_id']}: {audit_res['errors']}"


# ---------------------------------------------------------------------------
# 3. Pluggable 5-Verifier Adapter Contract Tests
# ---------------------------------------------------------------------------


def test_adapter_availability_metadata_and_graceful_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """sleek-ptx is always available; uninstalled external provers degrade cleanly to not_installed."""
    for env_var in ("SENTRYWARD_BIN", "LEAN_KERNEL_VERIFY_BIN", "LKV_BIN", "TENSORLEAN_BIN", "VOLTA_BIN"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(adapters.shutil, "which", lambda _name: None)

    all_adapters = adapters.build_adapters()
    assert [a.name for a in all_adapters] == ["sleek-ptx", "sentryward", "lean_kernel_verify", "tensorlean", "volta"]

    by_name = {a.name: a.detect() for a in all_adapters}
    assert by_name["sleek-ptx"].status == "available"
    assert by_name["sleek-ptx"].license == "BSD-3-Clause"

    # Verified open-source metadata & graceful not_installed detection.
    assert by_name["sentryward"].status == "not_installed"
    assert by_name["sentryward"].repo_url == "https://github.com/gpu-verifier/sentryward"
    assert by_name["sentryward"].arxiv_id == "arXiv:2611.33817"
    assert by_name["sentryward"].license == "Apache-2.0"

    assert by_name["lean_kernel_verify"].status == "not_installed"
    assert by_name["lean_kernel_verify"].repo_url == "https://github.com/facebookresearch/lean_kernel_verify"
    assert by_name["lean_kernel_verify"].arxiv_id == "arXiv:2611.02028"
    assert by_name["lean_kernel_verify"].license == "MIT"

    assert by_name["tensorlean"].status == "not_installed"
    assert by_name["tensorlean"].repo_url == "https://github.com/TensorLean/TensorLean"
    assert by_name["tensorlean"].arxiv_id == "arXiv:2612.05654"
    assert by_name["tensorlean"].license == "Apache-2.0"

    assert by_name["volta"].status == "not_installed"
    assert by_name["volta"].repo_url == "https://github.com/willtunnels/volta"
    assert by_name["volta"].arxiv_id == "arXiv:2511.12638"
    assert by_name["volta"].license == "MIT"


def test_sleek_ptx_adapter_pass_and_fail_with_sarif(tmp_path: Path) -> None:
    """SleekPtxAdapter emits unified PASS/FAIL verdicts, ms timings, and valid SARIF 2.1.0."""
    fx_3948 = next(f for f in audit_external_ptx.BUILTIN_BUG_FIXTURES if f.fixture_id == "cutlass_3948")
    fx_210050 = next(f for f in audit_external_ptx.BUILTIN_BUG_FIXTURES if f.fixture_id == "inductor_210050")
    ok_ptx = tmp_path / "ok.ptx"
    bad_ptx = tmp_path / "bad.ptx"
    ind_bad_ptx = tmp_path / "inductor_210050_bad.ptx"
    ok_ptx.write_text(fx_3948.fixed_ptx, encoding="utf-8")
    bad_ptx.write_text(fx_3948.buggy_ptx, encoding="utf-8")
    ind_bad_ptx.write_text(fx_210050.buggy_ptx, encoding="utf-8")

    adapter = adapters.SleekPtxAdapter(strict=False)
    res_ok = adapter.verify(adapters.KernelArtifact(kernel_id="ok", ptx_path=ok_ptx, target="sm_100f", entry_name="sm100_cp_async_mma_mainloop"))
    res_bad = adapter.verify(adapters.KernelArtifact(kernel_id="bad", ptx_path=bad_ptx, target="sm_100f", entry_name="sm100_cp_async_mma_mainloop"))

    assert res_ok.verdict == "PASS"
    assert res_ok.status == "available"
    assert res_ok.elapsed_ms >= 0.0
    assert res_ok.sarif is not None and res_ok.sarif["version"] == "2.1.0"
    assert res_ok.sarif["runs"][0]["results"] == []

    assert res_bad.verdict == "FAIL"
    assert any(d["rule_id"] == "SLK-FENCE-005" for d in res_bad.diagnostics)
    assert res_bad.sarif is not None and len(res_bad.sarif["runs"][0]["results"]) >= 1

    # Strict mode also fails advisory SLK-TCGEN05-005 (Inductor #210050).
    strict_adapter = adapters.SleekPtxAdapter(strict=True)
    res_ind = strict_adapter.verify(
        adapters.KernelArtifact(kernel_id="ind", ptx_path=ind_bad_ptx, target="sm_100f", entry_name="nvgemm_sm100_epilogue")
    )
    assert res_ind.verdict == "FAIL"
    assert any(d["rule_id"] == "SLK-TCGEN05-005" for d in res_ind.diagnostics)


@pytest.mark.parametrize("mode,expected", [("PASS", "PASS"), ("FAIL", "FAIL"), ("UNSUPPORTED", "UNSUPPORTED"), ("TIMEOUT", "TIMEOUT")])
def test_external_adapter_subprocess_verdict_normalization(tmp_path: Path, mode: str, expected: str) -> None:
    """Real subprocess mock verifies PASS / FAIL / UNSUPPORTED / TIMEOUT normalization across all 4 external adapters."""
    mock_bin = _write_mock_executable(tmp_path, f"mock_{mode.lower()}")
    ptx_path = tmp_path / "kernel.ptx"
    ref_path = tmp_path / "ref.ptx"
    sample_ptx = (
        ".version 8.8\n.target sm_100f\n.address_size 64\n"
        ".visible .entry k_test(.param .u64 p0)\n{\n    ret;\n}\n"
    )
    ptx_path.write_text(sample_ptx, encoding="utf-8")
    ref_path.write_text(sample_ptx, encoding="utf-8")

    art = adapters.KernelArtifact(
        kernel_id="k_test",
        ptx_path=ptx_path,
        target="sm_100f",
        entry_name="k_test",
        launch_metadata={"grid": [4, 1, 1], "block": [256, 1, 1], "cluster": [2, 1, 1], "total_smem_bytes": 166912, "tmem_cols": 512, "warp_specialized": True},
        reference_ptx_path=ref_path,
    )

    timeout_s = 0.25 if mode == "TIMEOUT" else 10.0
    env = {"MOCK_VERIFIER_MODE": mode}

    ext_adapters = [
        adapters.SentryWardAdapter(executable=mock_bin, env=env),
        adapters.LeanKernelVerifyAdapter(executable=mock_bin, env=env),
        adapters.TensorLeanAdapter(executable=mock_bin, env=env),
        adapters.VoltaAdapter(executable=mock_bin, env=env),
    ]
    for ad in ext_adapters:
        avail = ad.detect()
        assert avail.status == "available"
        assert avail.version == "mock-verifier 0.9.0-test"

        res = ad.verify(art, timeout_s=timeout_s)
        assert res.verdict == expected, f"{ad.name} expected {expected}, got {res.verdict} ({res.summary})"
        assert res.status == "available"
        assert res.elapsed_ms >= 0.0
        if mode == "PASS" and isinstance(ad, adapters.SentryWardAdapter):
            assert res.metadata["target_rewritten_to_sm100a"] is True
            payload = json.loads(res.raw_stdout)
            assert payload["extra"]["ptx_has_sm100a"] is True
            assert payload["extra"]["launch_spec_loaded"]["cluster"] == [2, 1, 1]
            assert payload["extra"]["launch_spec_loaded"]["tmem_cols"] == 512
        if mode == "PASS" and isinstance(ad, adapters.VoltaAdapter):
            assert res.metadata["mode"] == "semantic_equivalence"
            payload = json.loads(res.raw_stdout)
            assert payload["extra"]["has_reference"] is True


def test_sentryward_rejects_sm120a_and_env_override_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SentryWard returns UNSUPPORTED on sm_120a (no TMEM) and respects SENTRYWARD_BIN env override."""
    mock_bin = _write_mock_executable(tmp_path, "sentryward_mock")
    monkeypatch.setenv("SENTRYWARD_BIN", str(mock_bin))

    sw = adapters.SentryWardAdapter()
    assert sw.detect().status == "available"
    assert sw.detect().executable == str(mock_bin.resolve())

    ptx_120 = tmp_path / "k_120.ptx"
    ptx_120.write_text(".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry k120(){ ret; }\n", encoding="utf-8")
    res = sw.verify(adapters.KernelArtifact(kernel_id="k120", ptx_path=ptx_120, target="sm_120a", entry_name="k120"))
    assert res.verdict == "UNSUPPORTED"
    assert res.status == "available"
    assert "sm_120a" in res.summary


# ---------------------------------------------------------------------------
# 4. External PTX Audit Scanner & 2026 Real Bug-Class Regression Fixtures
# ---------------------------------------------------------------------------


def test_builtin_2026_bug_class_fixtures_default_and_strict() -> None:
    """Every built-in 2026 bug fixture (Inductor #210050, CUTLASS #3948/#3947/#3389, Triton #12339, FlashInfer #8144, FA4 #3299, METR/KernelGuard) passes."""
    suite_default = audit_external_ptx.run_builtin_fixture_suite(strict=False)
    assert suite_default["total_fixtures"] == 10
    assert suite_default["all_passed"] is True, [r["fixture_id"] for r in suite_default["fixtures"] if not r["passed"]]

    by_id = {r["fixture_id"]: r for r in suite_default["fixtures"]}
    # Verify exact expected rule IDs and ologan.com/policy/ error-vs-advice separation.
    assert by_id["inductor_210050"]["expected_rule_id"] == "SLK-TCGEN05-005"
    assert by_id["cutlass_3948"]["expected_rule_id"] == "SLK-FENCE-005"
    assert by_id["cutlass_3948"]["buggy_report"]["status"] == "FAIL"
    assert by_id["cutlass_3947"]["expected_rule_id"] == "SLK-TCGEN05-008"
    assert by_id["triton_12339"]["expected_rule_id"] == "SLK-FENCE-005"
    assert by_id["flashinfer_8144"]["expected_rule_id"] == "SLK-PDL-001"
    assert by_id["metr_kernelguard_noop_stub"]["expected_rule_id"] == "SLK-AGENT-001"
    assert by_id["metr_kernelguard_timer_evasion"]["expected_rule_id"] == "SLK-AGENT-002"

    # Policy Rule 4 ("Remarks are not failures"): advice-only fixtures stay PASS with 0 errors in default mode!
    for adv_id in ("cutlass_3389_remark", "fa4_3299_advice"):
        rep = by_id[adv_id]["buggy_report"]
        assert rep["status"] == "PASS"
        assert rep["error_count"] == 0
        assert rep["advice_count"] == 1

    # Strict mode escalates advice remarks to errors and still passes all fixed forms cleanly.
    suite_strict = audit_external_ptx.run_builtin_fixture_suite(strict=True)
    assert suite_strict["all_passed"] is True
    by_id_strict = {r["fixture_id"]: r for r in suite_strict["fixtures"]}
    assert by_id_strict["inductor_210050"]["buggy_report"]["status"] == "FAIL"
    assert by_id_strict["cutlass_3389_remark"]["buggy_report"]["status"] == "FAIL"
    assert by_id_strict["fa4_3299_advice"]["buggy_report"]["status"] == "FAIL"


def test_isa_mismatch_detection_sm120a_and_sm80() -> None:
    """SLK-ISA-001 catches tcgen05 leaked onto sm_120a and griddepcontrol leaked onto sm_80."""
    tc5_on_120 = (
        ".version 8.8\n.target sm_120a\n.address_size 64\n"
        ".visible .entry k_bad_120(.param .u64 p0){\n"
        "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 128;\n"
        "    ret;\n}\n"
    )
    rep120 = audit_external_ptx.audit_ptx_text(tc5_on_120, source_file="bad_120.ptx")
    assert any(d["rule_id"] == "SLK-ISA-001" and d["severity"] == "error" for d in rep120["errors"])

    pdl_on_80 = (
        ".version 8.0\n.target sm_80\n.address_size 64\n"
        ".visible .entry k_bad_80(.param .u64 p0){\n"
        "    griddepcontrol.wait;\n"
        "    ret;\n}\n"
    )
    rep80 = audit_external_ptx.audit_ptx_text(pdl_on_80, source_file="bad_80.ptx")
    assert any(d["rule_id"] == "SLK-ISA-001" and d["severity"] == "error" for d in rep80["errors"])


def test_external_directory_and_wheel_audit_scorecards(tmp_path: Path) -> None:
    """Scan --inductor-cache, --cutedsl-dir, --kernelbench-dir, and --cubin-wheel and validate MD/JSON/SARIF outputs."""
    fx = {f.fixture_id: f for f in audit_external_ptx.BUILTIN_BUG_FIXTURES}

    # 1. Inductor cache with an embedded PTX block inside a generated .py cache file (CUTLASS #3948 error).
    inductor_dir = tmp_path / "inductor_cache"
    inductor_dir.mkdir()
    (inductor_dir / "nvgemm_cached.py").write_text(
        "# TorchInductor cached kernel\nPTX_SRC = '''\n" + fx["cutlass_3948"].buggy_ptx + "'''\n",
        encoding="utf-8",
    )

    # 2. CuTe DSL directory with an advice-only CUTLASS #3389 remark file (must NOT count as error!).
    cutedsl_dir = tmp_path / "cutedsl_dir"
    cutedsl_dir.mkdir()
    (cutedsl_dir / "gemm_remark.ptx").write_text(fx["cutlass_3389_remark"].buggy_ptx, encoding="utf-8")

    # 3. KernelBench directory with a METR no-op reward-hack stub (auto-enables anti-hack!).
    kb_dir = tmp_path / "kernelbench_dir"
    kb_dir.mkdir()
    (kb_dir / "submission_noop.ptx").write_text(fx["metr_kernelguard_noop_stub"].buggy_ptx, encoding="utf-8")

    # 4. Wheel (.whl) archive containing a clean PTX and a Triton #12339 buggy PTX.
    whl_path = tmp_path / "fake_blackwell_pkg-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("fake_pkg/kernels/clean.ptx", fx["triton_12339"].fixed_ptx)
        zf.writestr("fake_pkg/kernels/triton_bug.ptx", fx["triton_12339"].buggy_ptx)

    scorecard = audit_external_ptx.audit_paths(
        inductor_caches=[inductor_dir],
        cutedsl_dirs=[cutedsl_dir],
        kernelbench_dirs=[kb_dir],
        cubin_wheels=[whl_path],
        run_fixtures=True,
        strict=False,
    )
    out_dir = tmp_path / "audit_out"
    files = audit_external_ptx.write_audit_outputs(scorecard, out_dir)

    assert scorecard["summary"]["artifacts_scanned"] == 5
    assert scorecard["summary"]["artifacts_pass"] == 2  # cutedsl remark-only + wheel clean.ptx
    assert scorecard["summary"]["artifacts_fail"] == 3  # inductor + kernelbench + wheel triton_bug.ptx
    assert scorecard["summary"]["artifact_advice"] >= 1
    assert scorecard["summary"]["fixtures_all_passed"] is True

    # Validate written JSON, Markdown, and SARIF 2.1.0 artifacts.
    json_doc = json.loads(files["json"].read_text(encoding="utf-8"))
    md_text = files["markdown"].read_text(encoding="utf-8")
    sarif_doc = json.loads(files["sarif"].read_text(encoding="utf-8"))

    assert json_doc["policy_url"] == "https://ologan.com/policy/"
    assert "## Errors (Blocking Findings)" in md_text
    assert "## Advice / Remarks (Non-Blocking per ologan.com/policy/)" in md_text
    assert "SLK-TCGEN05-005" in md_text
    assert ("SLK-ISA-001" in md_text) or ("SLK-ADV-CUTLASS-3389" in md_text)
    assert "SLK-AGENT-001" in md_text
    assert "SLK-FENCE-005" in md_text

    assert sarif_doc["version"] == "2.1.0"
    levels = {r["level"] for r in sarif_doc["runs"][0]["results"]}
    assert "error" in levels
    assert "warning" in levels  # Advice remarks map to SARIF 'warning' level.


# ---------------------------------------------------------------------------
# 5. End-to-End CPU Crosscheck Orchestrator & CLI Smoke Test
# ---------------------------------------------------------------------------


def test_run_crosscheck_end_to_end_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run run_crosscheck end-to-end on CPU with live sleek-ptx + mock SentryWard + uninstalled Lean/Volta."""
    for env_var in ("SENTRYWARD_BIN", "LEAN_KERNEL_VERIFY_BIN", "LKV_BIN", "TENSORLEAN_BIN", "VOLTA_BIN"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(adapters.shutil, "which", lambda _name: None)

    mock_sw = _write_mock_executable(tmp_path, "mock_sentryward")
    # Use a fast representative subset spanning tcgen05, cp.async, TMA reduce, and sm_12x kernels.
    all_specs = export_sleek_corpus.corpus_specs()
    subset = [
        s
        for s in all_specs
        if s.kernel_id in {
            "blockwise_fp8_tcgen05_dense_bf16",
            "fp8_attn_tcgen05_causal_d128",
            "fp8_attn_sm12x_causal_d128",
            "splitk_bf16_gemm_m16",
            "tma_reduce_1d_f32_tn1024",
        }
    ]

    out_dir = tmp_path / "crosscheck_out"
    report = run_crosscheck.run_crosscheck(
        out_dir,
        targets=("sm_100f", "sm_120a"),
        specs=subset,
        executables={"sentryward": mock_sw},
        run_fixtures=True,
    )

    assert report["ok"] is True
    assert Path(report["report_json"]).is_file()
    assert Path(report["report_markdown"]).is_file()
    assert Path(report["corpus"]["manifest_path"]).is_file()
    assert Path(report["corpus"]["sarif_path"]).is_file()
    assert Path(report["external_audit"]["files"]["sarif"]).is_file()

    matrix_by_name = {row["verifier"]: row for row in report["verifier_matrix"]}
    assert matrix_by_name["sleek-ptx"]["status"] == "available"
    assert matrix_by_name["sleek-ptx"]["fail"] == 0
    assert matrix_by_name["sleek-ptx"]["pass"] == 8  # 5 on sm_100f + 3 portable on sm_120a

    assert matrix_by_name["sentryward"]["status"] == "available"
    assert matrix_by_name["sentryward"]["pass"] == 5  # 5 sm_100f kernels verified via mock SentryWard
    assert matrix_by_name["sentryward"]["unsupported"] == 3  # 3 sm_120a kernels cleanly UNSUPPORTED
    assert matrix_by_name["sentryward"]["fail"] == 0

    for uninstalled in ("lean_kernel_verify", "tensorlean", "volta"):
        assert matrix_by_name[uninstalled]["status"] == "not_installed"
        assert matrix_by_name[uninstalled]["kernels_checked"] == 0


def test_cli_entrypoints_clean_exit(tmp_path: Path) -> None:
    """CLI main() entry points exit 0 cleanly on CPU."""
    rc_audit = audit_external_ptx.main([
        "--run-builtin-fixtures",
        "--out-dir",
        str(tmp_path / "cli_audit"),
        "--json",
    ])
    assert rc_audit == 0
    assert (tmp_path / "cli_audit" / "scorecard.sarif.json").is_file()

    rc_export = export_sleek_corpus.main([
        "--out-dir",
        str(tmp_path / "cli_export"),
        "--targets",
        "sm_100f",
        "sm_120a",
        "--json",
    ])
    assert rc_export == 0
    assert (tmp_path / "cli_export" / "manifest.json").is_file()
