// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Sleek Schema-8 manifest parser and host-contract verifier (matching `sleek-host-verify` + read-only checks).

use std::collections::{BTreeMap, BTreeSet};

use crate::json::{self, Value};

pub const SUPPORTED_SCHEMAS: &[i64] = &[8];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractError {
    Manifest(String),
    Extent(String),
    Argument(String),
    Alias(String),
    ReadOnly(String),
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContractError::Manifest(s) => write!(f, "ManifestError: {s}"),
            ContractError::Extent(s) => write!(f, "ExtentError: {s}"),
            ContractError::Argument(s) => write!(f, "ArgumentError: {s}"),
            ContractError::Alias(s) => write!(f, "AliasError: {s}"),
            ContractError::ReadOnly(s) => write!(f, "ReadOnlyError: {s}"),
        }
    }
}

impl std::error::Error for ContractError {}

#[derive(Debug, Clone)]
pub struct ManifestArg {
    pub name: String,
    pub kind: String,
    pub role: String,
    pub dtype: String,
    pub dims: Vec<String>,
    pub contiguous: Option<String>,
    pub align: usize,
    pub element_bits: usize,
    pub stride_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct ExtentRule {
    pub dim: String,
    pub gemm_dim: Option<String>,
    pub multiple: i64,
    pub equal: Option<i64>,
    pub ceil_of: Option<String>,
    pub by: Option<i64>,
    pub same_as: Option<String>,
    pub why: String,
}

#[derive(Debug, Clone)]
pub struct InPlaceRule {
    pub allowed_pairs: BTreeSet<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub program: String,
    pub family: String,
    pub arguments: Vec<ManifestArg>,
    pub extents: Vec<ExtentRule>,
    pub has_max_active_clusters: bool,
    pub has_raster_m: bool,
    pub in_place: Option<InPlaceRule>,
}

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub data_ptr: u64,
    pub byte_len: usize,
    pub dtype: String,
    pub itemsize: usize,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub read_only: bool,
}

fn dtype_ok(want: &str, got: &str) -> bool {
    if want == got {
        return true;
    }
    let is_code_byte = matches!(
        want,
        "float8_e4m3fn" | "float8_e5m2" | "float4_e2m1fn" | "float8_e8m0fnu"
    );
    (is_code_byte && got == "uint8") || (want == "uint8" && got == "bool")
}

pub type CheckedArgs = (BTreeMap<String, i64>, Vec<(String, usize)>);

impl Manifest {
    pub fn from_json_str(text: &str) -> Result<Self, ContractError> {
        let root = json::parse(text).map_err(ContractError::Manifest)?;
        let obj = if let Some(inner) = root.get("manifest") {
            inner
        } else {
            &root
        };
        let program = obj.get("program").and_then(Value::as_str).unwrap_or("?").to_string();
        let schema = obj
            .get("manifest_schema")
            .and_then(Value::as_i64)
            .ok_or_else(|| ContractError::Manifest(format!("{program}: missing manifest_schema")))?;
        if !SUPPORTED_SCHEMAS.contains(&schema) {
            return Err(ContractError::Manifest(format!(
                "{program}: manifest_schema {schema} unsupported (supported: 8)"
            )));
        }
        let family = obj.get("family").and_then(Value::as_str).unwrap_or("gemm").to_string();

        let raw_args = obj
            .get("arguments")
            .and_then(Value::as_arr)
            .ok_or_else(|| ContractError::Manifest(format!("{program}: missing arguments array")))?;
        let mut arguments = Vec::with_capacity(raw_args.len());
        for a in raw_args {
            let name = a
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| ContractError::Manifest("argument missing name".into()))?
                .to_string();
            let kind = a.get("kind").and_then(Value::as_str).unwrap_or("data").to_string();
            let role = a.get("role").and_then(Value::as_str).unwrap_or("input").to_string();
            let dtype = a.get("dtype").and_then(Value::as_str).unwrap_or("").to_string();
            let dims = a
                .get("dims")
                .and_then(Value::as_arr)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let contiguous = a.get("contiguous").and_then(Value::as_str).map(String::from);
            let align = a.get("align").and_then(Value::as_i64).unwrap_or(16) as usize;
            let element_bits = a.get("element_bits").and_then(Value::as_i64).unwrap_or(0) as usize;
            let stride_bytes = a.get("stride_bytes").and_then(Value::as_i64).unwrap_or(0) as usize;
            arguments.push(ManifestArg {
                name,
                kind,
                role,
                dtype,
                dims,
                contiguous,
                align,
                element_bits,
                stride_bytes,
            });
        }

        let mut extents = Vec::new();
        if let Some(raw_ext) = obj.get("extents").and_then(Value::as_arr) {
            for e in raw_ext {
                let dim = e
                    .get("dim")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ContractError::Manifest("extent missing dim".into()))?
                    .to_string();
                let gemm_dim = e.get("gemm_dim").and_then(Value::as_str).map(String::from);
                let multiple = e.get("multiple").and_then(Value::as_i64).unwrap_or(1);
                let equal = e.get("equal").and_then(Value::as_i64);
                let ceil_of = e.get("ceil_of").and_then(Value::as_str).map(String::from);
                let by = e.get("by").and_then(Value::as_i64);
                let same_as = e.get("same_as").and_then(Value::as_str).map(String::from);
                let why = e.get("why").and_then(Value::as_str).unwrap_or("").to_string();
                extents.push(ExtentRule {
                    dim,
                    gemm_dim,
                    multiple,
                    equal,
                    ceil_of,
                    by,
                    same_as,
                    why,
                });
            }
        }

        let mut has_max_active_clusters = false;
        let mut has_raster_m = false;
        if let Some(la) = obj.get("launch_arguments").and_then(Value::as_arr) {
            for item in la {
                match item.get("name").and_then(Value::as_str) {
                    Some("max_active_clusters") => has_max_active_clusters = true,
                    Some("raster_m") => has_raster_m = true,
                    _ => {}
                }
            }
        }

        let mut in_place = None;
        if let Some(ip) = obj.get("in_place") {
            let mut allowed_pairs = BTreeSet::new();
            if let Some(pairs) = ip.get("allowed").and_then(Value::as_arr) {
                for pair in pairs {
                    if let Some(arr) = pair.as_arr()
                        && arr.len() == 2
                        && let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str())
                    {
                        allowed_pairs.insert((a.to_string(), b.to_string()));
                        allowed_pairs.insert((b.to_string(), a.to_string()));
                    }
                }
            }
            in_place = Some(InPlaceRule { allowed_pairs });
        }

        Ok(Manifest {
            program,
            family,
            arguments,
            extents,
            has_max_active_clusters,
            has_raster_m,
            in_place,
        })
    }

    pub fn check_extents(&self, dims: &BTreeMap<String, i64>) -> Result<(), ContractError> {
        let gemm = self.family == "gemm";
        for e in &self.extents {
            let Some(&val) = dims.get(&e.dim) else { continue };
            let name = match (&e.gemm_dim, gemm) {
                (Some(gd), true) => format!("{} (the GEMM's {gd})", e.dim),
                _ => e.dim.clone(),
            };
            if let Some(eq) = e.equal
                && val != eq
            {
                return Err(ContractError::Extent(format!(
                    "{name} = {val}, the object takes exactly {eq}: {}",
                    e.why
                )));
            }
            if let (Some(src), Some(by)) = (&e.ceil_of, e.by)
                && let Some(&src_val) = dims.get(src)
            {
                let want = (src_val + by - 1) / by;
                if val != want {
                    return Err(ContractError::Extent(format!(
                        "{name} = {val}, expected ceil({src} / {by}) = {want}: {}",
                        e.why
                    )));
                }
            }
            if e.multiple > 1 && val % e.multiple != 0 {
                return Err(ContractError::Extent(format!(
                    "{name} = {val} is not a multiple of {}: {}",
                    e.multiple, e.why
                )));
            }
            if let Some(other) = &e.same_as
                && let Some(&ov) = dims.get(other)
                && val != ov
            {
                return Err(ContractError::Extent(format!(
                    "{name} = {val}, {other} = {ov}: {}",
                    e.why
                )));
            }
        }
        Ok(())
    }

    pub fn check_arguments(&self, tensors: &BTreeMap<String, TensorDesc>) -> Result<CheckedArgs, ContractError> {
        let expected_names: BTreeSet<&str> = self.arguments.iter().map(|a| a.name.as_str()).collect();
        let got_names: BTreeSet<&str> = tensors.keys().map(String::as_str).collect();
        if expected_names != got_names {
            let missing: Vec<_> = expected_names.difference(&got_names).copied().collect();
            let extra: Vec<_> = got_names.difference(&expected_names).copied().collect();
            return Err(ContractError::Argument(format!(
                "{}: argument mismatch (missing={missing:?}, unexpected={extra:?})",
                self.program
            )));
        }

        let mut dims: BTreeMap<String, i64> = BTreeMap::new();
        let mut seen: BTreeMap<String, String> = BTreeMap::new();
        for a in &self.arguments {
            let t = &tensors[&a.name];
            if (a.role == "output" || a.role == "inout") && t.read_only {
                return Err(ContractError::ReadOnly(format!(
                    "{}: output tensor {} is marked read-only (DLPACK_FLAG_BITMASK_READ_ONLY)",
                    self.program, a.name
                )));
            }
            if !dtype_ok(&a.dtype, &t.dtype) {
                return Err(ContractError::Argument(format!(
                    "{}: expected dtype {}, got {}",
                    a.name, a.dtype, t.dtype
                )));
            }
            if a.kind == "data" {
                let rank = t.shape.len();
                let ok_rank = if a.dims.len() == 1 {
                    rank == 1
                } else {
                    rank == 2 || (rank == 3 && t.shape[2] == 1)
                };
                if !ok_rank {
                    return Err(ContractError::Argument(format!(
                        "{}: dims {:?} incompatible with shape {:?}",
                        a.name, a.dims, t.shape
                    )));
                }
                for (d, &ext) in a.dims.iter().zip(t.shape.iter()) {
                    if ext <= 0 {
                        return Err(ContractError::Extent(format!(
                            "{d}: {} has non-positive extent {ext}",
                            a.name
                        )));
                    }
                    if let Some(&prev) = dims.get(d) {
                        if prev != ext {
                            return Err(ContractError::Extent(format!(
                                "{d}: {} has {ext}, {} has {prev}",
                                a.name, seen[d]
                            )));
                        }
                    } else {
                        dims.insert(d.clone(), ext);
                        seen.insert(d.clone(), a.name.clone());
                    }
                }
            }
        }

        self.check_extents(&dims)?;

        let gemm = self.family == "gemm";
        let mut leads = Vec::with_capacity(self.arguments.len());
        for a in &self.arguments {
            let t = &tensors[&a.name];
            if t.data_ptr == 0 {
                return Err(ContractError::Argument(format!("{}: null data pointer", a.name)));
            }
            if a.align > 1 && (t.data_ptr as usize) % a.align != 0 {
                return Err(ContractError::Argument(format!(
                    "{}: not {}-byte aligned (address {:#x})",
                    a.name, a.align, t.data_ptr
                )));
            }
            if a.kind == "data" {
                let contig = a
                    .contiguous
                    .as_deref()
                    .ok_or_else(|| ContractError::Manifest(format!("{}: missing contiguous dim", a.name)))?;
                let lead = a.dims.iter().position(|d| d == contig).ok_or_else(|| {
                    ContractError::Manifest(format!(
                        "{}: contiguous dim {contig} not in {:?}",
                        a.name, a.dims
                    ))
                })?;
                if t.strides.iter().any(|&s| s < 0) {
                    return Err(ContractError::Argument(format!(
                        "{}: negative strides are forbidden, got {:?}",
                        a.name, t.strides
                    )));
                }
                if t.shape[lead] > 1 && t.strides[lead] != 1 {
                    return Err(ContractError::Argument(format!(
                        "{}: must be contiguous along {contig} (stride 1), got strides {:?}",
                        a.name, t.strides
                    )));
                }
                let need = if gemm { 16 } else { a.stride_bytes };
                let per_bits = if a.element_bits > 0 {
                    a.element_bits
                } else {
                    t.itemsize * 8
                };
                if need > 0 {
                    for i in 0..a.dims.len() {
                        if i != lead && t.shape[i] > 1 {
                            let stride_bits = (t.strides[i] as usize)
                                .checked_mul(per_bits)
                                .ok_or_else(|| ContractError::Argument(format!("{}: stride overflow", a.name)))?;
                            if stride_bits % (need * 8) != 0 {
                                return Err(ContractError::Argument(format!(
                                    "{}: stride along {} ({} elements) is not a multiple of {need} bytes",
                                    a.name, a.dims[i], t.strides[i]
                                )));
                            }
                        }
                    }
                }
                leads.push((a.name.clone(), lead));
            } else if a.kind == "scales" {
                if t.shape.len() != 1 || t.strides != vec![1] {
                    return Err(ContractError::Argument(format!(
                        "{}: scales must be 1-D contiguous, got shape {:?} strides {:?}",
                        a.name, t.shape, t.strides
                    )));
                }
                leads.push((a.name.clone(), 0));
            }
        }

        let names: Vec<&str> = self.arguments.iter().map(|a| a.name.as_str()).collect();
        let roles: BTreeMap<&str, &str> = self
            .arguments
            .iter()
            .map(|a| (a.name.as_str(), a.role.as_str()))
            .collect();
        for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let (na, nb) = (names[i], names[j]);
                let (ra, rb) = (roles[na], roles[nb]);
                if ra != "output" && rb != "output" && ra != "inout" && rb != "inout" {
                    continue;
                }
                let ta = &tensors[na];
                let tb = &tensors[nb];
                let a0 = ta.data_ptr;
                let a1 = a0.saturating_add(ta.byte_len as u64);
                let b0 = tb.data_ptr;
                let b1 = b0.saturating_add(tb.byte_len as u64);
                let overlaps = a0 < b1 && b0 < a1;
                if !overlaps {
                    continue;
                }
                let allowed = if (ra == "output" || ra == "inout") && (rb == "output" || rb == "inout") {
                    false
                } else if let Some(ref ip) = self.in_place {
                    ip.allowed_pairs.contains(&(na.to_string(), nb.to_string())) && a0 == b0
                } else {
                    false
                };
                if !allowed {
                    return Err(ContractError::Alias(format!(
                        "{}: {na} ({ra}) and {nb} ({rb}) overlap in memory without manifest in_place permission",
                        self.program
                    )));
                }
            }
        }

        Ok((dims, leads))
    }
}
