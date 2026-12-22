// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Sleek Schema-3 verification record parser and launch-gating invariant checker.

use crate::json::{self, Value};
use crate::sha256::sha256_hex;

pub const SCHEMA3_VERSION: i64 = 3;
pub const VALID_RECORD_CLASSES: &[&str] = &["contract", "exact", "exact-on-product", "bound", "attested"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Schema3Error {
    Parse(String),
    UnsupportedSchema(i64),
    InvalidClass(String),
    MissingFingerprint(String),
    NotVerified(String),
    TargetMismatch { record_target: String, device_arch: String },
    DigestMismatch(String),
    ProgramMismatch { record_program: String, manifest_program: String },
}

impl std::fmt::Display for Schema3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Schema3Error::Parse(s) => write!(f, "Schema3ParseError: {s}"),
            Schema3Error::UnsupportedSchema(v) => {
                write!(f, "Schema3Error: schema {v} unsupported (expected {SCHEMA3_VERSION})")
            }
            Schema3Error::InvalidClass(c) => write!(
                f,
                "Schema3Error: non-launchable verification class {c:?} (allowed: {VALID_RECORD_CLASSES:?})"
            ),
            Schema3Error::MissingFingerprint(s) => write!(f, "Schema3Error: missing fingerprint field {s}"),
            Schema3Error::NotVerified(s) => write!(f, "Schema3Error: record failed verification gate: {s}"),
            Schema3Error::TargetMismatch {
                record_target,
                device_arch,
            } => write!(
                f,
                "Schema3Error: target {record_target:?} incompatible with device {device_arch:?}"
            ),
            Schema3Error::DigestMismatch(s) => write!(f, "Schema3Error: digest mismatch: {s}"),
            Schema3Error::ProgramMismatch {
                record_program,
                manifest_program,
            } => write!(
                f,
                "Schema3Error: record program {record_program:?} != manifest program {manifest_program:?}"
            ),
        }
    }
}

impl std::error::Error for Schema3Error {}

/// Parse `sm_<major><minor>[a|f]` into `(major, minor, suffix)`.
pub fn parse_arch_cc(arch: &str) -> Result<(u32, u32, Option<char>), String> {
    let s = arch.trim();
    let rest = s
        .strip_prefix("sm_")
        .ok_or_else(|| format!("invalid CUDA target architecture: {arch:?}"))?;
    let (digits, suffix) = if let Some(d) = rest.strip_suffix('a') {
        (d, Some('a'))
    } else if let Some(d) = rest.strip_suffix('f') {
        (d, Some('f'))
    } else {
        (rest, None)
    };
    if digits.len() < 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid CUDA target architecture: {arch:?}"));
    }
    let split = digits.len() - 1;
    let major: u32 = digits[..split]
        .parse()
        .map_err(|_| format!("invalid CUDA target major in {arch:?}"))?;
    let minor: u32 = digits[split..]
        .parse()
        .map_err(|_| format!("invalid CUDA target minor in {arch:?}"))?;
    Ok((major, minor, suffix))
}

/// Exact Sleek `target_matches_device` semantics:
/// - `a`-suffixed targets (`sm_120a`, `sm_100a`, `sm_103a`) require exact `(major, minor)` match.
/// - `f`-suffixed family targets (`sm_100f`, `sm_103f`) match any device in the same major family with `minor >= target_minor`.
pub fn target_matches_device(record_target: &str, device_arch: &str) -> bool {
    let Ok((rmaj, rmin, rsuf)) = parse_arch_cc(record_target) else {
        return false;
    };
    let Ok((dmaj, dmin, _)) = parse_arch_cc(device_arch) else {
        return false;
    };
    if rsuf == Some('f') {
        dmaj == rmaj && dmin >= rmin
    } else {
        dmaj == rmaj && dmin == rmin
    }
}

fn is_valid_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Debug, Clone)]
pub struct Schema3Record {
    pub program: String,
    pub target: String,
    pub norm: String,
    pub bag: String,
    pub record_class: String,
    pub deterministic: bool,
    pub numeric_hash: Option<String>,
    pub so_sha256: Option<String>,
    pub oracle_summary: String,
    pub verified_pass: bool,
}

impl Schema3Record {
    pub fn from_json_str(text: &str) -> Result<Self, Schema3Error> {
        let root = json::parse(text).map_err(Schema3Error::Parse)?;
        let schema = root
            .get("schema")
            .and_then(Value::as_i64)
            .ok_or_else(|| Schema3Error::Parse("missing integer 'schema' field".into()))?;
        if schema != SCHEMA3_VERSION {
            return Err(Schema3Error::UnsupportedSchema(schema));
        }

        let program = root
            .get("program")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if program.is_empty() {
            return Err(Schema3Error::Parse("missing non-empty 'program' field".into()));
        }

        let target = root
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        parse_arch_cc(&target).map_err(Schema3Error::Parse)?;

        let norm = root
            .get("norm")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !is_valid_hex(&norm) {
            return Err(Schema3Error::MissingFingerprint("norm".into()));
        }

        let bag = root
            .get("bag")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !is_valid_hex(&bag) {
            return Err(Schema3Error::MissingFingerprint("bag".into()));
        }

        let record_class = root
            .get("class")
            .and_then(Value::as_str)
            .ok_or_else(|| Schema3Error::InvalidClass("<missing>".into()))?
            .trim()
            .to_string();
        if !VALID_RECORD_CLASSES.contains(&record_class.as_str()) {
            return Err(Schema3Error::InvalidClass(record_class));
        }

        if record_class == "contract" {
            let contracts_ok = root
                .get("contracts")
                .and_then(Value::as_arr)
                .is_some_and(|a| !a.is_empty() && a.iter().all(|v| v.as_str().is_some_and(|s| !s.is_empty())));
            let domain_ok = root
                .get("domain")
                .and_then(Value::as_obj)
                .is_some_and(|o| !o.is_empty());
            let stmts_ok = root.get("verified_statements").is_some_and(|st| {
                st.get("vs_contract_oracle")
                    .and_then(|v| v.get("pass"))
                    .and_then(Value::as_bool)
                    == Some(true)
                    && st
                        .get("vs_uncontracted_f64")
                        .and_then(|v| v.get("pass"))
                        .and_then(Value::as_bool)
                        == Some(true)
            });
            if !(contracts_ok && domain_ok && stmts_ok) {
                return Err(Schema3Error::NotVerified(
                    "contract record missing required contracts/domain/verified_statements pass proofs".into(),
                ));
            }
        }

        let ver = root
            .get("verified")
            .ok_or_else(|| Schema3Error::NotVerified("missing 'verified' object".into()))?;
        let passed = ver.get("pass").and_then(Value::as_bool).unwrap_or(false);
        let oracle_summary = ver
            .get("oracle")
            .or_else(|| ver.get("check"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !passed || oracle_summary.is_empty() {
            return Err(Schema3Error::NotVerified(format!(
                "verified.pass={passed}, oracle/check empty={}",
                oracle_summary.is_empty()
            )));
        }

        let deterministic = root
            .get("deterministic")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let numeric_hash = root
            .get("numeric_hash")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let so_sha256 = root
            .get("so_sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        Ok(Self {
            program,
            target,
            norm,
            bag,
            record_class,
            deterministic,
            numeric_hash,
            so_sha256,
            oracle_summary,
            verified_pass: true,
        })
    }

    /// Compute the canonical content-bound verification digest sealing `(program, target, norm, bag, so_sha256)`.
    pub fn seal_digest(&self, actual_so_sha256: &str) -> String {
        let payload = format!(
            "sleek:schema3:v1|program={}|target={}|class={}|norm={}|bag={}|so_sha256={}",
            self.program,
            self.target,
            self.record_class,
            self.norm,
            self.bag,
            actual_so_sha256.to_ascii_lowercase()
        );
        sha256_hex(payload.as_bytes())
    }

    /// Enforce all Schema-3 artifact bindings prior to exposing a `TVMFFISafeCallType` entrypoint.
    pub fn verify_binding(
        &self,
        manifest_program: &str,
        device_arch: &str,
        expected_norm: Option<&str>,
        expected_bag: Option<&str>,
        expected_so_sha256: Option<&str>,
        actual_so_sha256: &str,
    ) -> Result<String, Schema3Error> {
        if !self.verified_pass {
            return Err(Schema3Error::NotVerified("verified_pass is false".into()));
        }
        if self.program != manifest_program {
            return Err(Schema3Error::ProgramMismatch {
                record_program: self.program.clone(),
                manifest_program: manifest_program.to_string(),
            });
        }
        if !target_matches_device(&self.target, device_arch) {
            return Err(Schema3Error::TargetMismatch {
                record_target: self.target.clone(),
                device_arch: device_arch.to_string(),
            });
        }
        if let Some(want_norm) = expected_norm
            && self.norm != want_norm
        {
            return Err(Schema3Error::DigestMismatch(format!(
                "PTX norm fingerprint mismatch (record={}, expected={want_norm})",
                self.norm
            )));
        }
        if let Some(want_bag) = expected_bag
            && self.bag != want_bag
        {
            return Err(Schema3Error::DigestMismatch(format!(
                "PTX bag fingerprint mismatch (record={}, expected={want_bag})",
                self.bag
            )));
        }
        let actual_lc = actual_so_sha256.to_ascii_lowercase();
        if let Some(ref rec_sha) = self.so_sha256
            && *rec_sha != actual_lc
        {
            return Err(Schema3Error::DigestMismatch(format!(
                "artifact .so SHA-256 mismatch vs Schema-3 record (record={rec_sha}, actual={actual_lc})"
            )));
        }
        if let Some(exp_sha) = expected_so_sha256 {
            let exp_lc = exp_sha.trim().to_ascii_lowercase();
            if exp_lc != actual_lc {
                return Err(Schema3Error::DigestMismatch(format!(
                    "artifact .so SHA-256 mismatch vs caller expectation (expected={exp_lc}, actual={actual_lc})"
                )));
            }
        }
        Ok(self.seal_digest(&actual_lc))
    }
}
