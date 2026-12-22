# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pluggable CLI/subprocess adapters for 4-way independent formal PTX verification.

Provides graceful availability detection (``status: "available" | "not_installed"``) and
unified verdict normalization (``PASS`` / ``FAIL`` / ``UNSUPPORTED`` / ``TIMEOUT`` +
``elapsed_ms``) across five PTX verifiers:

1. ``sleek-ptx`` (always available, BSD-3-Clause, ms-scale static PTX rules + ``STACK == 0 B`` + SARIF 2.1.0)
2. ``SentryWard`` (``github.com/gpu-verifier/sentryward``, Apache-2.0, ``arXiv:2611.33817``)
3. Meta ``lean_kernel_verify`` / LARK (``github.com/facebookresearch/lean_kernel_verify``, MIT, ``arXiv:2611.02028``)
4. ``TensorLean`` (``github.com/TensorLean/TensorLean``, Apache-2.0, ``arXiv:2612.05654``)
5. ``Volta`` (``github.com/willtunnels/volta``, MIT, ``arXiv:2511.12638``)

Zero-PyTorch core (``SLEEK_DSL_BLOCK=torch`` clean): Python stdlib + ``sleek_ptx`` only.
"""
from __future__ import annotations

import abc
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import sleek_ptx

Verdict = Literal["PASS", "FAIL", "UNSUPPORTED", "TIMEOUT"]
AvailabilityStatus = Literal["available", "not_installed"]

VALID_VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL", "UNSUPPORTED", "TIMEOUT"})
VALID_AVAILABILITY: frozenset[str] = frozenset({"available", "not_installed"})

_TARGET_LINE_RE = re.compile(r"^(\s*\.target\s+)([A-Za-z0-9_]+)(\s*)$", re.M)


@dataclass(frozen=True)
class AdapterAvailability:
    """Detection probe result for one PTX verifier adapter."""

    name: str
    display_name: str
    status: AvailabilityStatus
    executable: str | None
    version: str | None
    repo_url: str
    arxiv_id: str | None
    license: str
    supported_targets: tuple[str, ...]
    install_hint: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_targets"] = list(self.supported_targets)
        return data


@dataclass(frozen=True)
class KernelArtifact:
    """Normalized PTX artifact + launch metadata passed to any verifier adapter."""

    kernel_id: str
    ptx_path: Path
    target: str
    entry_name: str
    launch_metadata: Mapping[str, Any] = field(default_factory=dict)
    sha256: str = ""
    ptx_text: str | None = None
    binary_path: Path | None = None
    reference_ptx_path: Path | None = None

    @classmethod
    def from_manifest_record(cls, corpus_dir: str | Path, record: Mapping[str, Any]) -> KernelArtifact:
        """Construct a ``KernelArtifact`` from one ``manifest.json`` kernel record."""
        root = Path(corpus_dir).resolve()
        ptx_path = root / str(record["ptx_relpath"])
        return cls(
            kernel_id=str(record["kernel_id"]),
            ptx_path=ptx_path,
            target=str(record["target"]),
            entry_name=str(record.get("entry_name") or record["kernel_id"]),
            launch_metadata=dict(record.get("launch_metadata") or {}),
            sha256=str(record.get("sha256") or ""),
        )


@dataclass(frozen=True)
class VerifierResult:
    """Unified verdict record emitted by every PTX verifier adapter."""

    verifier: str
    kernel_id: str
    target: str
    verdict: Verdict
    elapsed_ms: float
    status: AvailabilityStatus
    tool_version: str | None = None
    summary: str = ""
    diagnostics: tuple[dict[str, Any], ...] = ()
    command: tuple[str, ...] = ()
    exit_code: int | None = None
    raw_stdout: str = ""
    raw_stderr: str = ""
    sarif: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_raw: bool = False, include_sarif: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "verifier": self.verifier,
            "kernel_id": self.kernel_id,
            "target": self.target,
            "verdict": self.verdict,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "status": self.status,
            "tool_version": self.tool_version,
            "summary": self.summary,
            "diagnostics": list(self.diagnostics),
            "command": list(self.command),
            "exit_code": self.exit_code,
            "metadata": dict(self.metadata),
        }
        if include_raw:
            out["raw_stdout"] = self.raw_stdout
            out["raw_stderr"] = self.raw_stderr
        if include_sarif and self.sarif is not None:
            out["sarif"] = self.sarif
        return out


def _probe_version(executable: str, args: Sequence[str] = ("--version",), timeout_s: float = 5.0) -> str | None:
    """Best-effort CLI version probe that never raises on unsupported flags."""
    try:
        proc = subprocess.run(
            [executable, *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = (proc.stdout or proc.stderr or "").strip()
    if not out:
        return None
    return out.splitlines()[0].strip()[:120]


def _normalize_verdict_token(raw: str | None) -> Verdict | None:
    if not raw:
        return None
    tok = raw.strip().upper()
    if tok in VALID_VERDICTS:
        return tok  # type: ignore[return-value]
    if tok in {"OK", "PROVED", "PROVEN", "VERIFIED", "SAFE", "EQUIVALENT", "VACUOUS", "CLEAN"}:
        return "PASS"
    if tok in {"FAILED", "BUG", "COUNTEREXAMPLE", "UNSAFE", "RACE", "DEADLOCK", "VIOLATION", "NOT_EQUIVALENT", "ERROR"}:
        return "FAIL"
    if tok in {"UNKNOWN", "SKIP", "SKIPPED", "PARSE_ERROR", "UNIMPLEMENTED", "NOT_SUPPORTED"}:
        return "UNSUPPORTED"
    if tok in {"TIMED_OUT", "DEADLINE_EXCEEDED"}:
        return "TIMEOUT"
    return None


def _parse_external_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    *,
    unsupported_exit_codes: frozenset[int] = frozenset({2, 3}),
) -> tuple[Verdict, str, list[dict[str, Any]], dict[str, Any]]:
    """Parse JSON or structured CLI output from an external verifier into a unified verdict."""
    combined_stdout = stdout.strip()
    combined_stderr = stderr.strip()
    meta: dict[str, Any] = {}
    diags: list[dict[str, Any]] = []

    # 1. Try JSON payload on stdout (full stdout or last JSON line).
    json_payload: dict[str, Any] | None = None
    if combined_stdout:
        for candidate in (combined_stdout, combined_stdout.splitlines()[-1].strip()):
            if candidate.startswith("{") and candidate.endswith("}"):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        json_payload = parsed
                        break
                except ValueError:
                    pass

    if json_payload is not None:
        raw_v = (
            json_payload.get("verdict")
            or json_payload.get("status")
            or json_payload.get("result")
            or json_payload.get("outcome")
        )
        norm = _normalize_verdict_token(str(raw_v)) if raw_v is not None else None
        raw_diags = json_payload.get("diagnostics") or json_payload.get("findings") or json_payload.get("counterexamples")
        if isinstance(raw_diags, list):
            for item in raw_diags:
                if isinstance(item, dict):
                    diags.append(dict(item))
                else:
                    diags.append({"message": str(item), "severity": "error"})
        summary = str(json_payload.get("summary") or json_payload.get("message") or raw_v or "")
        for key in ("proof_obligations", "axioms", "smt_queries", "target", "mode"):
            if key in json_payload:
                meta[key] = json_payload[key]
        if norm is not None:
            return norm, summary or norm, diags, meta

    # 2. Fallback heuristic text classification for standard CLI verifiers.
    blob = f"{combined_stdout}\n{combined_stderr}".strip()
    upper = blob.upper()

    if any(k in upper for k in ("TIMEOUT", "TIMED OUT", "TIME LIMIT EXCEEDED")):
        return "TIMEOUT", (blob.splitlines()[0] if blob else "verifier timed out"), diags, meta
    if any(k in upper for k in ("UNSUPPORTED", "NOT SUPPORTED", "PARSE ERROR", "UNIMPLEMENTED INSTRUCTION", "UNKNOWN OPCODE")):
        return "UNSUPPORTED", (blob.splitlines()[0] if blob else "unsupported PTX construct"), diags, meta
    if any(k in upper for k in ("COUNTEREXAMPLE", "DATA RACE", "DEADLOCK", "VIOLATION", "NOT EQUIVALENT", "UNSAFE", "VERIFICATION FAILED")):
        msg = blob.splitlines()[0] if blob else "verification failed"
        if not diags:
            diags.append({"severity": "error", "message": msg})
        return "FAIL", msg, diags, meta
    if exit_code == 0:
        msg = blob.splitlines()[0] if blob else "verified (exit 0)"
        return "PASS", msg, diags, meta
    if exit_code in unsupported_exit_codes:
        msg = blob.splitlines()[0] if blob else f"unsupported (exit {exit_code})"
        return "UNSUPPORTED", msg, diags, meta
    msg = blob.splitlines()[0] if blob else f"verifier exited with code {exit_code}"
    if not diags:
        diags.append({"severity": "error", "message": msg})
    return "FAIL", msg, diags, meta


class VerifierAdapter(abc.ABC):
    """Base interface implemented by every PTX verifier adapter."""

    name: str
    display_name: str
    repo_url: str
    arxiv_id: str | None
    license: str
    supported_targets: tuple[str, ...]
    install_hint: str

    @abc.abstractmethod
    def detect(self) -> AdapterAvailability:
        """Probe whether the backing verifier is installed and runnable on this host."""

    @abc.abstractmethod
    def verify(self, artifact: KernelArtifact, *, timeout_s: float = 120.0) -> VerifierResult:
        """Run verification on one PTX artifact and return a normalized :class:`VerifierResult`."""


class SleekPtxAdapter(VerifierAdapter):
    """Built-in ``sleek-ptx`` static verifier adapter (always available, ms-scale, SARIF 2.1.0)."""

    name = "sleek-ptx"
    display_name = "sleek-ptx (OLOGAN)"
    repo_url = "https://github.com/ologan/sleek"
    arxiv_id = None
    license = "BSD-3-Clause"
    supported_targets = ("sm_80", "sm_90a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f", "sm_120a", "sm_121a")
    install_hint = "pip install sleek-ptx"

    def __init__(
        self,
        *,
        strict: bool = False,
        pdl_entry_wait: bool = False,
        anti_hack: bool = False,
        max_stack: int = 0,
    ) -> None:
        self.strict = bool(strict)
        self.pdl_entry_wait = bool(pdl_entry_wait)
        self.anti_hack = bool(anti_hack)
        self.max_stack = int(max_stack)

    def detect(self) -> AdapterAvailability:
        rules = sleek_ptx.list_rules()
        return AdapterAvailability(
            name=self.name,
            display_name=self.display_name,
            status="available",
            executable="python -m sleek_ptx",
            version=f"{sleek_ptx.__version__} ({len(rules)} rules)",
            repo_url=self.repo_url,
            arxiv_id=self.arxiv_id,
            license=self.license,
            supported_targets=self.supported_targets,
            install_hint=self.install_hint,
            reason="in-process Python stdlib verifier always available",
        )

    def verify(self, artifact: KernelArtifact, *, timeout_s: float = 120.0) -> VerifierResult:
        del timeout_s  # Millisecond-scale deterministic in-process execution.
        t0 = time.perf_counter()
        ptx_text = artifact.ptx_text if artifact.ptx_text is not None else artifact.ptx_path.read_text(encoding="utf-8", errors="replace")

        reps = sleek_ptx.lint_text(ptx_text)
        diag_sig = inspect.signature(sleek_ptx.diagnostics)
        diag_kwargs: dict[str, Any] = {
            "require_pdl_entry_wait": self.pdl_entry_wait,
            "strict": self.strict,
            "source_file": str(artifact.ptx_path),
            "include_pdl_active": True,
        }
        if "anti_hack" in diag_sig.parameters:
            diag_kwargs["anti_hack"] = self.anti_hack
        if "pdl_expected" in diag_sig.parameters:
            diag_kwargs["pdl_expected"] = self.pdl_entry_wait
        diags: list[dict[str, Any]] = list(sleek_ptx.diagnostics(reps, **diag_kwargs))

        # Check compiled ELF STACK == 0 B whenever an associated binary object is supplied.
        max_stack_seen: int | None = None
        if artifact.binary_path is not None and artifact.binary_path.is_file() and self.max_stack >= 0:
            try:
                sass_info = sleek_ptx.inspect_object(artifact.binary_path, with_sass=False)
                max_stack_seen = int(sass_info.get("max_stack", 0))
                if max_stack_seen > self.max_stack:
                    spill_rule = sleek_ptx.get_rule("SLK-SPILL-001")
                    for cubin in sass_info.get("cubins", []):
                        for fn in cubin.get("functions", []):
                            stk = int(fn.get("stack", 0))
                            if stk > self.max_stack:
                                diags.append({
                                    "rule_id": spill_rule.rule_id,
                                    "severity": "error",
                                    "function": str(fn.get("function", artifact.entry_name)),
                                    "line": f"REG:{fn.get('reg', 0)} STACK:{stk} LOCAL:{fn.get('local', 0)}",
                                    "line_number": None,
                                    "message": f"local-memory stack spill STACK={stk} B exceeds limit max_stack={self.max_stack} B",
                                    "fix": spill_rule.fix,
                                    "source_file": str(artifact.binary_path),
                                })
            except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError, OSError):
                # cuobjdump unavailable or binary has no embedded device ELF; PTX verification still succeeds.
                pass

        verdict_sig = inspect.signature(sleek_ptx.verdict)
        v_kwargs: dict[str, Any] = {
            "require_pdl_entry_wait": self.pdl_entry_wait,
            "strict": self.strict,
            "include_pdl_active": True,
        }
        if "anti_hack" in verdict_sig.parameters:
            v_kwargs["anti_hack"] = self.anti_hack
        if "pdl_expected" in verdict_sig.parameters:
            v_kwargs["pdl_expected"] = self.pdl_entry_wait
        raw_verdict = sleek_ptx.verdict(reps, **v_kwargs)
        error_count = sum(1 for d in diags if d.get("severity") == "error")
        advice_count = sum(1 for d in diags if d.get("severity") != "error")
        norm_verdict: Verdict = "FAIL" if (raw_verdict == "fail" or error_count > 0) else "PASS"

        sarif_doc = sleek_ptx.to_sarif(diags, tool_version=sleek_ptx.__version__, rules=sleek_ptx.list_rules())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        summary = (
            f"sleek-ptx {raw_verdict.upper()} "
            f"(rules={len(sleek_ptx.list_rules())}, errors={error_count}, advice={advice_count}"
            + (f", max_stack={max_stack_seen}B" if max_stack_seen is not None else "")
            + ")"
        )
        return VerifierResult(
            verifier=self.name,
            kernel_id=artifact.kernel_id,
            target=artifact.target,
            verdict=norm_verdict,
            elapsed_ms=elapsed_ms,
            status="available",
            tool_version=sleek_ptx.__version__,
            summary=summary,
            diagnostics=tuple(diags),
            command=("sleek-ptx", "check", str(artifact.ptx_path)),
            exit_code=0 if norm_verdict == "PASS" else 1,
            sarif=sarif_doc,
            metadata={
                "sleek_ptx_verdict": raw_verdict,
                "rules_checked": len(sleek_ptx.list_rules()),
                "errors": error_count,
                "advice": advice_count,
                "strict": self.strict,
                "max_stack_seen": max_stack_seen,
            },
        )


class _SubprocessVerifierAdapter(VerifierAdapter):
    """Shared subprocess execution, detection, staging, and verdict normalization base."""

    env_vars: tuple[str, ...] = ()
    binary_candidates: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        executable: str | Path | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._explicit_executable = str(executable) if executable is not None else None
        self._extra_args = tuple(str(a) for a in extra_args)
        self._extra_env = dict(env) if env is not None else {}

    def _resolve_executable(self) -> str | None:
        if self._explicit_executable:
            p = Path(self._explicit_executable)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
            found = shutil.which(self._explicit_executable)
            return found

        for var in self.env_vars:
            val = os.environ.get(var, "").strip()
            if not val:
                continue
            p = Path(val)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
            found = shutil.which(val)
            if found:
                return found

        for cand in self.binary_candidates:
            found = shutil.which(cand)
            if found:
                return found
        return None

    def detect(self) -> AdapterAvailability:
        exe = self._resolve_executable()
        if exe is None:
            return AdapterAvailability(
                name=self.name,
                display_name=self.display_name,
                status="not_installed",
                executable=None,
                version=None,
                repo_url=self.repo_url,
                arxiv_id=self.arxiv_id,
                license=self.license,
                supported_targets=self.supported_targets,
                install_hint=self.install_hint,
                reason=f"no executable found (checked env={list(self.env_vars)}, PATH={list(self.binary_candidates)})",
            )
        ver = _probe_version(exe)
        return AdapterAvailability(
            name=self.name,
            display_name=self.display_name,
            status="available",
            executable=exe,
            version=ver,
            repo_url=self.repo_url,
            arxiv_id=self.arxiv_id,
            license=self.license,
            supported_targets=self.supported_targets,
            install_hint=self.install_hint,
            reason="executable located on host",
        )

    def _target_supported(self, artifact: KernelArtifact) -> tuple[bool, str]:
        if not self.supported_targets:
            return True, ""
        tgt = artifact.target.lower()
        if tgt in self.supported_targets:
            return True, ""
        return False, f"{self.display_name} does not support PTX target {artifact.target!r} (supports {list(self.supported_targets)})"

    @abc.abstractmethod
    def _prepare_command(
        self,
        exe: str,
        artifact: KernelArtifact,
        staging_dir: Path,
    ) -> tuple[list[str], dict[str, Any]]:
        """Build the exact argv list and adapter metadata for invoking the external tool."""

    def verify(self, artifact: KernelArtifact, *, timeout_s: float = 120.0) -> VerifierResult:
        t0 = time.perf_counter()
        avail = self.detect()
        if avail.status != "available" or avail.executable is None:
            return VerifierResult(
                verifier=self.name,
                kernel_id=artifact.kernel_id,
                target=artifact.target,
                verdict="UNSUPPORTED",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                status="not_installed",
                tool_version=None,
                summary=f"{self.display_name} not installed ({self.install_hint})",
                metadata={"install_hint": self.install_hint, "repo_url": self.repo_url},
            )

        ok_tgt, why_tgt = self._target_supported(artifact)
        if not ok_tgt:
            return VerifierResult(
                verifier=self.name,
                kernel_id=artifact.kernel_id,
                target=artifact.target,
                verdict="UNSUPPORTED",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                status="available",
                tool_version=avail.version,
                summary=why_tgt,
                metadata={"unsupported_target": artifact.target},
            )

        run_env = dict(os.environ)
        run_env.update(self._extra_env)

        with tempfile.TemporaryDirectory(prefix=f"crosscheck_{self.name}_") as tmp_dir:
            staging = Path(tmp_dir)
            cmd, extra_meta = self._prepare_command(avail.executable, artifact, staging)
            if self._extra_args:
                cmd.extend(self._extra_args)

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=run_env,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return VerifierResult(
                    verifier=self.name,
                    kernel_id=artifact.kernel_id,
                    target=artifact.target,
                    verdict="TIMEOUT",
                    elapsed_ms=elapsed_ms,
                    status="available",
                    tool_version=avail.version,
                    summary=f"{self.display_name} exceeded timeout ({timeout_s:.1f}s)",
                    command=tuple(cmd),
                    exit_code=None,
                    raw_stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    raw_stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                    metadata=extra_meta,
                )
            except OSError as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return VerifierResult(
                    verifier=self.name,
                    kernel_id=artifact.kernel_id,
                    target=artifact.target,
                    verdict="UNSUPPORTED",
                    elapsed_ms=elapsed_ms,
                    status="available",
                    tool_version=avail.version,
                    summary=f"failed to invoke {self.display_name}: {exc}",
                    command=tuple(cmd),
                    metadata=extra_meta,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            verdict, summary, diags, parsed_meta = _parse_external_output(proc.stdout, proc.stderr, proc.returncode)
            merged_meta = {**parsed_meta, **extra_meta}
            return VerifierResult(
                verifier=self.name,
                kernel_id=artifact.kernel_id,
                target=artifact.target,
                verdict=verdict,
                elapsed_ms=elapsed_ms,
                status="available",
                tool_version=avail.version,
                summary=summary,
                diagnostics=tuple(diags),
                command=tuple(cmd),
                exit_code=proc.returncode,
                raw_stdout=proc.stdout,
                raw_stderr=proc.stderr,
                metadata=merged_meta,
            )


class SentryWardAdapter(_SubprocessVerifierAdapter):
    """Adapter for SentryWard (``github.com/gpu-verifier/sentryward``, Apache-2.0, ``arXiv:2611.33817``).

    Targets Blackwell ``sm_100a`` warp-specialized PTX kernels with explicit launch specs
    (grid, block, cluster, shared memory). When fed family-portable ``sm_100f`` PTX, stages a
    launch-spec JSON and optionally translates ``.target sm_100f`` -> ``.target sm_100a`` for
    ``sm_100a``-only SentryWard builds.
    """

    name = "sentryward"
    display_name = "SentryWard"
    repo_url = "https://github.com/gpu-verifier/sentryward"
    arxiv_id = "arXiv:2611.33817"
    license = "Apache-2.0"
    supported_targets = ("sm_100a", "sm_100f")
    install_hint = "git clone https://github.com/gpu-verifier/sentryward && follow README (set SENTRYWARD_BIN)"
    env_vars = ("SENTRYWARD_BIN",)
    binary_candidates = ("sentryward",)

    def __init__(
        self,
        *,
        executable: str | Path | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        rewrite_sm100f_to_sm100a: bool = True,
    ) -> None:
        super().__init__(executable=executable, extra_args=extra_args, env=env)
        self.rewrite_sm100f_to_sm100a = bool(rewrite_sm100f_to_sm100a)

    def _prepare_command(
        self,
        exe: str,
        artifact: KernelArtifact,
        staging_dir: Path,
    ) -> tuple[list[str], dict[str, Any]]:
        ptx_input = artifact.ptx_path
        rewritten = False
        if self.rewrite_sm100f_to_sm100a and artifact.target == "sm_100f":
            raw_ptx = artifact.ptx_text if artifact.ptx_text is not None else artifact.ptx_path.read_text(encoding="utf-8", errors="replace")
            patched = _TARGET_LINE_RE.sub(r"\1sm_100a\3", raw_ptx, count=1)
            ptx_input = staging_dir / f"{artifact.kernel_id}_sm100a.ptx"
            ptx_input.write_text(patched, encoding="utf-8")
            rewritten = True

        lm = dict(artifact.launch_metadata)
        launch_spec = {
            "entry": artifact.entry_name,
            "target": "sm_100a" if rewritten else artifact.target,
            "grid": lm.get("grid", [1, 1, 1]),
            "block": lm.get("block", [128, 1, 1]),
            "cluster": lm.get("cluster", [1, 1, 1]),
            "smem_bytes": int(lm.get("total_smem_bytes", 0)),
            "tmem_cols": int(lm.get("tmem_cols", 0)),
            "warp_specialized": bool(lm.get("warp_specialized", False)),
        }
        spec_path = staging_dir / f"{artifact.kernel_id}_launch_spec.json"
        spec_path.write_text(json.dumps(launch_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        cmd = [
            exe,
            "--ptx",
            str(ptx_input),
            "--launch-spec",
            str(spec_path),
            "--entry",
            artifact.entry_name,
            "--json",
        ]
        meta = {
            "target_rewritten_to_sm100a": rewritten,
            "launch_spec": launch_spec,
        }
        return cmd, meta


class LeanKernelVerifyAdapter(_SubprocessVerifierAdapter):
    """Adapter for Meta ``lean_kernel_verify`` / LARK (MIT, ``arXiv:2611.02028``)."""

    name = "lean_kernel_verify"
    display_name = "Meta lean_kernel_verify (LARK)"
    repo_url = "https://github.com/facebookresearch/lean_kernel_verify"
    arxiv_id = "arXiv:2611.02028"
    license = "MIT"
    supported_targets = ("sm_90a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_120a")
    install_hint = "git clone https://github.com/facebookresearch/lean_kernel_verify && lake build (set LEAN_KERNEL_VERIFY_BIN)"
    env_vars = ("LEAN_KERNEL_VERIFY_BIN", "LKV_BIN")
    binary_candidates = ("lean-kernel-verify", "lean_kernel_verify", "lkv")

    def _prepare_command(
        self,
        exe: str,
        artifact: KernelArtifact,
        staging_dir: Path,
    ) -> tuple[list[str], dict[str, Any]]:
        del staging_dir
        lm = dict(artifact.launch_metadata)
        block = lm.get("block", [128, 1, 1])
        cmd = [
            exe,
            "verify",
            "--ptx",
            str(artifact.ptx_path),
            "--entry",
            artifact.entry_name,
            "--block-x",
            str(block[0]),
            "--json",
        ]
        return cmd, {"mode": "mechanical_lean4_safety"}


class TensorLeanAdapter(_SubprocessVerifierAdapter):
    """Adapter for TensorLean (``github.com/TensorLean/TensorLean``, Apache-2.0, ``arXiv:2612.05654``)."""

    name = "tensorlean"
    display_name = "TensorLean"
    repo_url = "https://github.com/TensorLean/TensorLean"
    arxiv_id = "arXiv:2612.05654"
    license = "Apache-2.0"
    supported_targets = ("sm_90a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_120a")
    install_hint = "git clone https://github.com/TensorLean/TensorLean && lake build (set TENSORLEAN_BIN)"
    env_vars = ("TENSORLEAN_BIN",)
    binary_candidates = ("tensorlean", "tensor-lean")

    def _prepare_command(
        self,
        exe: str,
        artifact: KernelArtifact,
        staging_dir: Path,
    ) -> tuple[list[str], dict[str, Any]]:
        del staging_dir
        cmd = [
            exe,
            "check",
            "--ptx",
            str(artifact.ptx_path),
            "--entry",
            artifact.entry_name,
            "--target",
            artifact.target,
            "--json",
        ]
        return cmd, {"mode": "lean4_smt_ptx"}


class VoltaAdapter(_SubprocessVerifierAdapter):
    """Adapter for Volta (``github.com/willtunnels/volta``, MIT, ``arXiv:2511.12638``)."""

    name = "volta"
    display_name = "Volta"
    repo_url = "https://github.com/willtunnels/volta"
    arxiv_id = "arXiv:2511.12638"
    license = "MIT"
    supported_targets = ("sm_80", "sm_90a", "sm_100a", "sm_100f", "sm_120a")
    install_hint = "git clone https://github.com/willtunnels/volta && pip install -e . (set VOLTA_BIN)"
    env_vars = ("VOLTA_BIN",)
    binary_candidates = ("volta",)

    def _prepare_command(
        self,
        exe: str,
        artifact: KernelArtifact,
        staging_dir: Path,
    ) -> tuple[list[str], dict[str, Any]]:
        del staging_dir
        cmd = [
            exe,
            "--ptx",
            str(artifact.ptx_path),
            "--entry",
            artifact.entry_name,
        ]
        mode = "drf_safety"
        if artifact.reference_ptx_path is not None:
            cmd.extend(["--reference", str(artifact.reference_ptx_path)])
            mode = "semantic_equivalence"
        cmd.append("--json")
        return cmd, {"mode": mode}


ADAPTER_CLASSES: dict[str, type[VerifierAdapter]] = {
    "sleek-ptx": SleekPtxAdapter,
    "sentryward": SentryWardAdapter,
    "lean_kernel_verify": LeanKernelVerifyAdapter,
    "tensorlean": TensorLeanAdapter,
    "volta": VoltaAdapter,
}


def build_adapters(
    names: Sequence[str] | None = None,
    *,
    strict: bool = False,
    anti_hack: bool = False,
    max_stack: int = 0,
    executables: Mapping[str, str | Path] | None = None,
) -> list[VerifierAdapter]:
    """Instantiate the requested verifier adapters in canonical order (all 5 by default)."""
    selected = list(names) if names is not None else list(ADAPTER_CLASSES.keys())
    exe_map = dict(executables) if executables is not None else {}
    out: list[VerifierAdapter] = []
    for raw_name in selected:
        key = raw_name.strip().lower()
        if key not in ADAPTER_CLASSES:
            raise KeyError(f"unknown verifier adapter {raw_name!r}; expected one of {list(ADAPTER_CLASSES)}")
        cls = ADAPTER_CLASSES[key]
        if cls is SleekPtxAdapter:
            out.append(SleekPtxAdapter(strict=strict, anti_hack=anti_hack, max_stack=max_stack))
        else:
            out.append(cls(executable=exe_map.get(key)))  # type: ignore[call-arg]
    return out


__all__ = [
    "ADAPTER_CLASSES",
    "VALID_AVAILABILITY",
    "VALID_VERDICTS",
    "AdapterAvailability",
    "KernelArtifact",
    "LeanKernelVerifyAdapter",
    "SentryWardAdapter",
    "SleekPtxAdapter",
    "TensorLeanAdapter",
    "VerifierAdapter",
    "VerifierResult",
    "VoltaAdapter",
    "build_adapters",
]
