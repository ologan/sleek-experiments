// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Parser for CuTe DSL `export_to_c` generated C headers (`<name>.h`), matching `sleek-host-verify`.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldType {
    VoidPtr,
    Int32,
    Int64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructField {
    pub ty: FieldType,
    pub name: String,
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrapperParam {
    pub ty: String,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct ParsedHeader {
    pub entry_symbol: String,
    pub init_symbol: String,
    pub load_symbol: String,
    pub structs: BTreeMap<String, Vec<StructField>>,
    pub params: Vec<WrapperParam>,
}

fn find_between<'a>(haystack: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    let i = haystack.find(prefix)?;
    let rest = &haystack[i + prefix.len()..];
    let j = rest.find(suffix)?;
    Some(&rest[..j])
}

fn find_symbol_ending(text: &str, needle: &str, terminator: &str) -> Option<String> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(terminator) {
        let end = offset + rel;
        let mut s = end;
        while s > 0 {
            let b = text.as_bytes()[s - 1];
            if b.is_ascii_alphanumeric() || b == b'_' {
                s -= 1;
            } else {
                break;
            }
        }
        let sym = &text[s..end];
        if sym.starts_with("_mlir_") && sym.contains(needle) {
            return Some(sym.to_string());
        }
        offset = end + terminator.len();
    }
    None
}

pub fn parse_header(text: &str) -> Result<ParsedHeader, String> {
    let init_symbol = find_symbol_ending(text, "_cuda_init", "(void **);")
        .ok_or_else(|| "header missing _mlir_*_cuda_init(void **);".to_string())?;
    let load_symbol = find_symbol_ending(text, "_cuda_load_to_device", "(void **);")
        .ok_or_else(|| "header missing _mlir_*_cuda_load_to_device(void **);".to_string())?;
    let entry_symbol = find_symbol_ending(text, "__mlir_ciface_", "(void **args, int32_t num_args);")
        .ok_or_else(|| "header missing _mlir_*__mlir_ciface_*(void **args, int32_t num_args);".to_string())?;

    let mut structs = BTreeMap::new();
    let mut rest = text;
    while let Some(idx) = rest.find("typedef struct {") {
        let after = &rest[idx + "typedef struct {".len()..];
        let close = after
            .find('}')
            .ok_or_else(|| "unterminated typedef struct".to_string())?;
        let body = &after[..close];
        let tail = &after[close + 1..];
        let semi = tail
            .find(';')
            .ok_or_else(|| "missing ';' after typedef struct".to_string())?;
        let tname = tail[..semi].trim();
        if tname.contains("_Tensor_") && tname.ends_with("_t") {
            let mut fields = Vec::new();
            for raw_line in body.lines() {
                let line = raw_line.trim();
                if line.is_empty() {
                    continue;
                }
                let line = line.trim_end_matches(';').trim();
                let (ty, rhs) = if let Some(r) = line.strip_prefix("void *") {
                    (FieldType::VoidPtr, r.trim())
                } else if let Some(r) = line.strip_prefix("int32_t ") {
                    (FieldType::Int32, r.trim())
                } else if let Some(r) = line.strip_prefix("int64_t ") {
                    (FieldType::Int64, r.trim())
                } else {
                    return Err(format!("unsupported struct field in {tname}: {line:?}"));
                };
                let (fname, count) = if let Some(lb) = rhs.find('[') {
                    let rb = rhs.find(']').ok_or_else(|| format!("missing ']' in {line:?}"))?;
                    let cnt = rhs[lb + 1..rb]
                        .trim()
                        .parse::<usize>()
                        .map_err(|e| format!("bad array length in {line:?}: {e}"))?;
                    (rhs[..lb].trim().to_string(), cnt)
                } else {
                    (rhs.to_string(), 0)
                };
                fields.push(StructField { ty, name: fname, count });
            }
            structs.insert(tname.to_string(), fields);
        }
        rest = &tail[semi + 1..];
    }

    let wrap_pos = text
        .find("static inline int32_t cute_dsl_")
        .ok_or_else(|| "header missing static inline int32_t cute_dsl_*_wrapper".to_string())?;
    let sig = find_between(&text[wrap_pos..], "(", ")").ok_or_else(|| "malformed wrapper signature".to_string())?;
    let mut params = Vec::new();
    for (i, raw) in sig.split(',').enumerate() {
        if i == 0 {
            continue;
        }
        let p = raw.trim();
        let mut parts = p.split_whitespace();
        let ty = parts
            .next()
            .ok_or_else(|| format!("empty param {p:?}"))?
            .to_string();
        let last = parts
            .last()
            .ok_or_else(|| format!("param missing name {p:?}"))?;
        let name = last.trim_start_matches('*').to_string();
        params.push(WrapperParam { ty, name });
    }

    Ok(ParsedHeader {
        entry_symbol,
        init_symbol,
        load_symbol,
        structs,
        params,
    })
}
