// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Verified-artifact loader & zero-UB `TVMFFISafeCallType` dispatcher for Sleek exported `.so` objects.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::abi::{
    DLTensor, K_DL_CPU, K_DL_CUDA, K_DL_CUDA_MANAGED, K_TVM_FFI_DLTENSOR_PTR, K_TVM_FFI_INT,
    K_TVM_FFI_OPAQUE_PTR, SLEEK_FFI_ERR_DISPATCH, SLEEK_FFI_ERR_INVALID_ARG, SLEEK_FFI_ERR_LOAD,
    SLEEK_FFI_ERR_MANIFEST, SLEEK_FFI_ERR_READ_ONLY, SLEEK_FFI_ERR_SCHEMA3,
    SLEEK_FFI_OK, TVMFFIAny,
};
use crate::header::{FieldType, ParsedHeader, StructField, parse_header};
use crate::manifest::{ContractError, Manifest, TensorDesc};
use crate::schema3::Schema3Record;
use crate::sha256::sha256_file;

type InitFn = unsafe extern "C" fn(*mut *mut c_void);
type LoadFn = unsafe extern "C" fn(*mut *mut c_void);
type EntryFn = unsafe extern "C" fn(*mut *mut c_void, i32);

#[repr(C)]
struct InitArgs {
    library: *mut *mut *mut c_void,
    ret: *mut i32,
}

#[repr(C)]
struct LoadArgs {
    library: *mut *mut *mut c_void,
    device_id: *mut i32,
    ret: *mut i32,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty CString"));
}

pub fn set_last_error(msg: impl AsRef<str>) {
    let clean: String = msg
        .as_ref()
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("sleek-tvm-ffi error").expect("fallback CString"));
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cs;
    });
}

pub fn clear_last_error() {
    set_last_error("");
}

pub fn last_error_ptr() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

pub fn last_error_string() -> String {
    LAST_ERROR.with(|cell| cell.borrow().to_string_lossy().into_owned())
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub device_arch: String,
    pub sm_count: i32,
    pub device_count: i32,
    pub expected_norm: Option<String>,
    pub expected_bag: Option<String>,
    pub expected_so_sha256: Option<String>,
    pub allow_cpu_tensors: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            device_arch: "sm_120a".to_string(),
            sm_count: 1,
            device_count: 1,
            expected_norm: None,
            expected_bag: None,
            expected_so_sha256: None,
            allow_cpu_tensors: false,
        }
    }
}

fn dlopen_path(path: &Path, flags: libc::c_int) -> Result<*mut c_void, String> {
    let cpath = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| format!("NUL byte in path {}", path.display()))?;
    // SAFETY: `cpath` is a valid NUL-terminated C string.
    let h = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
    if h.is_null() {
        // SAFETY: `dlerror()` returns a static/TLS C string or null.
        let e = unsafe { libc::dlerror() };
        let why = if e.is_null() {
            "unknown".to_string()
        } else {
            // SAFETY: Non-null `dlerror()` pointer is a valid NUL-terminated string.
            unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
        };
        return Err(format!("dlopen({}) failed: {why}", path.display()));
    }
    Ok(h)
}

/// # Safety
/// `handle` must be a valid handle returned by `dlopen`, and the target symbol must match `T`'s C ABI.
unsafe fn dlsym_fn<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("NUL in symbol {name}"))?;
    // SAFETY: `handle` is valid and `cname` is NUL-terminated.
    let p = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if p.is_null() {
        return Err(format!("dlsym({name}) returned null"));
    }
    // SAFETY: Caller guarantees symbol has function pointer ABI `T` (pointer-sized).
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

/// Packs a C tensor descriptor struct matching the exact C ABI layout in `<name>.h`.
fn pack_tensor_struct(fields: &[StructField], t: &TensorDesc, lead: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    let align_to = |buf: &mut Vec<u8>, a: usize| {
        let rem = buf.len() % a;
        if rem != 0 {
            buf.resize(buf.len() + (a - rem), 0);
        }
    };
    let mut shp = t.shape.clone();
    while shp.len() < 3 {
        shp.push(1);
    }
    let mut st = t.strides.clone();
    if st.len() == 2 {
        st.push(t.shape[0].saturating_mul(t.shape[1]));
    }
    let dyn_strides: Vec<i64> = st
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if i != lead { Some(v) } else { None })
        .collect();

    for f in fields {
        match f.ty {
            FieldType::VoidPtr => {
                align_to(&mut buf, 8);
                buf.extend_from_slice(&t.data_ptr.to_ne_bytes());
            }
            FieldType::Int32 => {
                align_to(&mut buf, 4);
                let cnt = f.count.max(1);
                for i in 0..cnt {
                    let v = if f.name == "dynamic_shapes" {
                        shp.get(i).copied().unwrap_or(1) as i32
                    } else {
                        0
                    };
                    buf.extend_from_slice(&v.to_ne_bytes());
                }
            }
            FieldType::Int64 => {
                align_to(&mut buf, 8);
                let cnt = f.count.max(1);
                for i in 0..cnt {
                    let v = if f.name == "dynamic_strides" {
                        dyn_strides.get(i).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    buf.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
    }
    align_to(&mut buf, 8);
    buf
}

fn dltensor_to_desc(
    dlt: &DLTensor,
    read_only: bool,
    allow_cpu: bool,
    arg_name: &str,
) -> Result<TensorDesc, (i32, String)> {
    let dev_ok = match dlt.device.device_type {
        K_DL_CUDA | K_DL_CUDA_MANAGED => true,
        K_DL_CPU => allow_cpu,
        _ => false,
    };
    if !dev_ok {
        return Err((
            SLEEK_FFI_ERR_MANIFEST,
            format!(
                "{arg_name}: unsupported DLDevice(type={}, id={}) (allow_cpu={allow_cpu})",
                dlt.device.device_type, dlt.device.device_id
            ),
        ));
    }

    if dlt.ndim < 0 || dlt.ndim > 8 {
        return Err((
            SLEEK_FFI_ERR_MANIFEST,
            format!("{arg_name}: invalid DLTensor ndim={} (expected 0..=8)", dlt.ndim),
        ));
    }
    let ndim = dlt.ndim as usize;
    let dtype_str = dlt
        .dtype
        .to_sleek_name()
        .map_err(|e| (SLEEK_FFI_ERR_MANIFEST, format!("{arg_name}: {e}")))?;

    let shape = if ndim == 0 {
        Vec::new()
    } else {
        if dlt.shape.is_null() {
            return Err((
                SLEEK_FFI_ERR_INVALID_ARG,
                format!("{arg_name}: DLTensor shape pointer is null for ndim={ndim}"),
            ));
        }
        // SAFETY: `dlt.shape` is non-null and points to `ndim` `i64` elements per DLPack ABI.
        let s = unsafe { std::slice::from_raw_parts(dlt.shape, ndim) };
        s.to_vec()
    };

    let strides = if ndim == 0 {
        Vec::new()
    } else if dlt.strides.is_null() {
        // DLPack contract: NULL strides means compact row-major layout.
        let mut st = vec![1i64; ndim];
        let mut acc: i64 = 1;
        for i in (0..ndim).rev() {
            st[i] = acc;
            acc = acc.checked_mul(shape[i]).ok_or_else(|| {
                (
                    SLEEK_FFI_ERR_MANIFEST,
                    format!("{arg_name}: shape overflow computing compact strides"),
                )
            })?;
        }
        st
    } else {
        // SAFETY: `dlt.strides` is non-null and points to `ndim` `i64` elements per DLPack ABI.
        let s = unsafe { std::slice::from_raw_parts(dlt.strides, ndim) };
        s.to_vec()
    };

    let elem_bits = dlt.dtype.element_bits();
    let itemsize = dlt.dtype.itemsize_bytes();

    // Compute tight spanned byte length for alias overlap verification.
    let mut max_elem_idx: u128 = 0;
    let mut empty = false;
    for (&dim, &st) in shape.iter().zip(strides.iter()) {
        if dim < 0 {
            return Err((
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: negative shape extent {dim}"),
            ));
        }
        if st < 0 {
            return Err((
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: negative stride {st} is forbidden"),
            ));
        }
        if dim == 0 {
            empty = true;
            break;
        }
        let span = ((dim - 1) as u128).checked_mul(st as u128).ok_or_else(|| {
            (
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: stride span overflow"),
            )
        })?;
        max_elem_idx = max_elem_idx.checked_add(span).ok_or_else(|| {
            (
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: total span overflow"),
            )
        })?;
    }
    let byte_len = if empty {
        0
    } else {
        let total_elems = max_elem_idx + 1;
        let total_bits = total_elems.checked_mul(elem_bits as u128).ok_or_else(|| {
            (
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: byte_len overflow"),
            )
        })?;
        let bytes = total_bits.div_ceil(8);
        usize::try_from(bytes).map_err(|_| {
            (
                SLEEK_FFI_ERR_MANIFEST,
                format!("{arg_name}: byte_len exceeds usize"),
            )
        })?
    };

    let base_addr = dlt.data as usize as u64;
    let data_ptr = if base_addr == 0 {
        0
    } else {
        base_addr.checked_add(dlt.byte_offset).ok_or_else(|| {
            (
                SLEEK_FFI_ERR_INVALID_ARG,
                format!("{arg_name}: data + byte_offset overflow"),
            )
        })?
    };

    Ok(TensorDesc {
        data_ptr,
        byte_len,
        dtype: dtype_str.to_string(),
        itemsize,
        shape,
        strides,
        read_only,
    })
}

/// Verified outer handle sealing a Schema-3 record, Schema-8 manifest, C header, and loaded `.so`.
pub struct VerifiedKernelHandle {
    pub manifest: Manifest,
    pub header: ParsedHeader,
    pub schema3: Schema3Record,
    pub so_sha256: String,
    pub verified_digest: String,
    expected_verified_digest: String,
    entry: EntryFn,
    lib_handle: *mut c_void,
    _cuda_lib: Box<*mut c_void>,
    sm_count: i32,
    allow_cpu_tensors: bool,
    dispatch_count: AtomicU64,
    closed: AtomicBool,
}

impl VerifiedKernelHandle {
    /// Load and verify a Sleek exported `.so` + `.h` + Schema-8 `.manifest.json` + Schema-3 `.record.json`.
    pub fn load_from_paths(
        so_path: &Path,
        header_path: &Path,
        manifest_path: &Path,
        schema3_path: &Path,
        opts: &LoadOptions,
    ) -> Result<Self, (i32, String)> {
        let header_text = std::fs::read_to_string(header_path)
            .map_err(|e| (SLEEK_FFI_ERR_LOAD, format!("reading header {}: {e}", header_path.display())))?;
        let manifest_text = std::fs::read_to_string(manifest_path).map_err(|e| {
            (
                SLEEK_FFI_ERR_MANIFEST,
                format!("reading manifest {}: {e}", manifest_path.display()),
            )
        })?;
        let schema3_text = std::fs::read_to_string(schema3_path).map_err(|e| {
            (
                SLEEK_FFI_ERR_SCHEMA3,
                format!("reading Schema-3 record {}: {e}", schema3_path.display()),
            )
        })?;

        Self::load_with_metadata(so_path, &header_text, &manifest_text, &schema3_text, opts)
    }

    pub fn load_with_metadata(
        so_path: &Path,
        header_text: &str,
        manifest_text: &str,
        schema3_text: &str,
        opts: &LoadOptions,
    ) -> Result<Self, (i32, String)> {
        let header = parse_header(header_text).map_err(|e| (SLEEK_FFI_ERR_MANIFEST, e))?;
        let manifest = Manifest::from_json_str(manifest_text).map_err(|e| (SLEEK_FFI_ERR_MANIFEST, e.to_string()))?;
        let schema3 = Schema3Record::from_json_str(schema3_text).map_err(|e| (SLEEK_FFI_ERR_SCHEMA3, e.to_string()))?;

        // Hash the exact `.so` bytes on disk BEFORE dlopen (zero PTX / binary mutation).
        let so_sha256 = sha256_file(so_path).map_err(|e| (SLEEK_FFI_ERR_LOAD, e))?;
        let verified_digest = schema3
            .verify_binding(
                &manifest.program,
                &opts.device_arch,
                opts.expected_norm.as_deref(),
                opts.expected_bag.as_deref(),
                opts.expected_so_sha256.as_deref(),
                &so_sha256,
            )
            .map_err(|e| (SLEEK_FFI_ERR_SCHEMA3, e.to_string()))?;

        let n_data = manifest.arguments.len();
        if header.params.len() < n_data {
            return Err((
                SLEEK_FFI_ERR_MANIFEST,
                format!(
                    "{}: header has {} params, manifest requires at least {n_data}",
                    manifest.program,
                    header.params.len()
                ),
            ));
        }
        for p in &header.params[..n_data] {
            if !header.structs.contains_key(&p.ty) {
                return Err((
                    SLEEK_FFI_ERR_MANIFEST,
                    format!("{}: header missing tensor struct {}", manifest.program, p.ty),
                ));
            }
        }

        let lib_handle = dlopen_path(so_path, libc::RTLD_NOW | libc::RTLD_LOCAL)
            .map_err(|e| (SLEEK_FFI_ERR_LOAD, e))?;

        let resolve_and_init = || -> Result<(EntryFn, Box<*mut c_void>), (i32, String)> {
            // SAFETY: Symbols come from verified `export_to_c` `.so` matching parsed header ABI.
            let init_fn: InitFn = unsafe { dlsym_fn(lib_handle, &header.init_symbol) }
                .map_err(|e| (SLEEK_FFI_ERR_LOAD, e))?;
            // SAFETY: Same verified `.so` ABI.
            let load_fn: LoadFn = unsafe { dlsym_fn(lib_handle, &header.load_symbol) }
                .map_err(|e| (SLEEK_FFI_ERR_LOAD, e))?;
            // SAFETY: Same verified `.so` ABI.
            let entry: EntryFn = unsafe { dlsym_fn(lib_handle, &header.entry_symbol) }
                .map_err(|e| (SLEEK_FFI_ERR_LOAD, e))?;

            let mut cuda_lib: Box<*mut c_void> = Box::new(std::ptr::null_mut());
            let mut lib_ptr: *mut c_void = *cuda_lib;
            let mut lib_ptr_ptr: *mut *mut c_void = &mut lib_ptr;
            let mut ret: i32 = 0;

            let mut init_args = InitArgs {
                library: &mut lib_ptr_ptr,
                ret: &mut ret,
            };
            // SAFETY: `init_args` matches `_mlir_*_cuda_init(void**)` C ABI.
            unsafe { init_fn((&mut init_args as *mut InitArgs).cast()) };
            if ret != 0 {
                return Err((
                    SLEEK_FFI_ERR_LOAD,
                    format!("{}: _cuda_init returned error {ret}", manifest.program),
                ));
            }
            *cuda_lib = lib_ptr;

            for dev in 0..opts.device_count.max(1) {
                let mut dev_id = dev;
                let mut load_args = LoadArgs {
                    library: &mut lib_ptr_ptr,
                    device_id: &mut dev_id,
                    ret: &mut ret,
                };
                // SAFETY: `load_args` matches `_mlir_*_cuda_load_to_device(void**)` C ABI.
                unsafe { load_fn((&mut load_args as *mut LoadArgs).cast()) };
                if ret != 0 {
                    return Err((
                        SLEEK_FFI_ERR_LOAD,
                        format!("{}: _cuda_load_to_device({dev}) returned error {ret}", manifest.program),
                    ));
                }
            }
            Ok((entry, cuda_lib))
        };

        match resolve_and_init() {
            Ok((entry, cuda_lib)) => Ok(Self {
                manifest,
                header,
                schema3,
                so_sha256,
                expected_verified_digest: verified_digest.clone(),
                verified_digest,
                entry,
                lib_handle,
                _cuda_lib: cuda_lib,
                sm_count: opts.sm_count.max(1),
                allow_cpu_tensors: opts.allow_cpu_tensors,
                dispatch_count: AtomicU64::new(0),
                closed: AtomicBool::new(false),
            }),
            Err(err) => {
                // SAFETY: `lib_handle` was opened by `dlopen_path` above and is not owned elsewhere.
                unsafe { libc::dlclose(lib_handle) };
                Err(err)
            }
        }
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count.load(Ordering::Relaxed)
    }

    /// Re-verify Schema-3 digest seal, validate every `TVMFFIAny` tensor against Schema-8 manifest,
    /// pack CuTe-DSL C tensor descriptors, and dispatch to the verified `.so` symbol.
    pub fn safe_call(&self, args: &[TVMFFIAny], result: Option<&mut TVMFFIAny>) -> Result<(), (i32, String)> {
        if self.closed.load(Ordering::Acquire) {
            return Err((SLEEK_FFI_ERR_INVALID_ARG, "handle has been closed".into()));
        }

        // Gate 1: Schema-3 digest integrity check BEFORE touching any argument or `.so` symbol.
        let recomputed = self.schema3.seal_digest(&self.so_sha256);
        if !self.schema3.verified_pass
            || self.verified_digest != self.expected_verified_digest
            || recomputed != self.expected_verified_digest
        {
            return Err((
                SLEEK_FFI_ERR_SCHEMA3,
                format!(
                    "{}: Schema-3 verification seal mismatch; refusing dispatch",
                    self.manifest.program
                ),
            ));
        }

        // Gate 2: Argument count & TVMFFIAny type decoding.
        // Expected: `n_data` DLTensor args, plus optional trailing CUDA stream (`kTVMFFIOpaquePtr` or `kTVMFFIInt`).
        let n_data = self.manifest.arguments.len();
        if args.len() != n_data && args.len() != n_data + 1 {
            return Err((
                SLEEK_FFI_ERR_INVALID_ARG,
                format!(
                    "{}: expected {} tensor args (plus optional stream arg), got {}",
                    self.manifest.program,
                    n_data,
                    args.len()
                ),
            ));
        }

        let mut tensors = BTreeMap::new();
        for (idx, marg) in self.manifest.arguments.iter().enumerate() {
            let any = &args[idx];
            if any.type_index != K_TVM_FFI_DLTENSOR_PTR {
                return Err((
                    SLEEK_FFI_ERR_INVALID_ARG,
                    format!(
                        "{}: argument {} ({}) expected kTVMFFIDLTensorPtr ({}), got type_index={}",
                        self.manifest.program, idx, marg.name, K_TVM_FFI_DLTENSOR_PTR, any.type_index
                    ),
                ));
            }
            // SAFETY: `type_index == K_TVM_FFI_DLTENSOR_PTR` guarantees `v_ptr` holds a `DLTensor*`.
            let dlt_ptr = unsafe { any.payload.v_ptr }.cast::<DLTensor>();
            if dlt_ptr.is_null() {
                return Err((
                    SLEEK_FFI_ERR_INVALID_ARG,
                    format!("{}: argument {} ({}) has null DLTensor*", self.manifest.program, idx, marg.name),
                ));
            }
            // SAFETY: Non-null `DLTensor*` validated by caller per TVM-FFI C ABI.
            let dlt = unsafe { &*dlt_ptr };
            let desc = dltensor_to_desc(dlt, any.is_read_only_dltensor(), self.allow_cpu_tensors, &marg.name)?;
            tensors.insert(marg.name.clone(), desc);
        }

        let mut stream_val: *mut c_void = std::ptr::null_mut();
        if args.len() == n_data + 1 {
            let s_any = &args[n_data];
            if s_any.type_index == K_TVM_FFI_OPAQUE_PTR {
                // SAFETY: `type_index == K_TVM_FFI_OPAQUE_PTR` stores raw `void*`.
                stream_val = unsafe { s_any.payload.v_ptr };
            } else if s_any.type_index == K_TVM_FFI_INT {
                // SAFETY: `type_index == K_TVM_FFI_INT` stores integer handle.
                let raw = unsafe { s_any.payload.v_int64 };
                stream_val = (raw as usize) as *mut c_void;
            } else {
                return Err((
                    SLEEK_FFI_ERR_INVALID_ARG,
                    format!(
                        "{}: optional trailing stream argument must be OpaquePtr or Int, got type_index={}",
                        self.manifest.program, s_any.type_index
                    ),
                ));
            }
        }

        // Gate 3: Full Schema-8 manifest check (dtype, alignment, strides, extents, read-only output, aliasing).
        let (_dims, leads) = self.manifest.check_arguments(&tensors).map_err(|e| {
            let code = match e {
                ContractError::ReadOnly(_) => SLEEK_FFI_ERR_READ_ONLY,
                _ => SLEEK_FFI_ERR_MANIFEST,
            };
            (code, e.to_string())
        })?;
        let lead_map: BTreeMap<String, usize> = leads.into_iter().collect();

        // Gate 4: Pack CuTe-DSL C tensor structs & dispatch to already-verified `.so` entry symbol.
        let hparams = &self.header.params[..n_data];
        let mut packed_structs: Vec<Vec<u8>> = Vec::with_capacity(n_data);
        for p in hparams {
            let fields = self.header.structs.get(&p.ty).ok_or_else(|| {
                (
                    SLEEK_FFI_ERR_MANIFEST,
                    format!("{}: header missing struct {}", self.manifest.program, p.ty),
                )
            })?;
            let t = tensors.get(&p.name).ok_or_else(|| {
                (
                    SLEEK_FFI_ERR_MANIFEST,
                    format!("{}: missing tensor {}", self.manifest.program, p.name),
                )
            })?;
            let lead = lead_map[&p.name];
            packed_structs.push(pack_tensor_struct(fields, t, lead));
        }

        let mut extra_vals: Vec<i32> = Vec::new();
        if self.manifest.has_max_active_clusters {
            extra_vals.push(self.sm_count);
        }
        if self.manifest.has_raster_m {
            extra_vals.push(0);
        }
        let mut ret_val: i32 = 0;

        let mut arg_ptrs: Vec<*mut c_void> = Vec::with_capacity(n_data + extra_vals.len() + 2);
        for buf in &mut packed_structs {
            arg_ptrs.push(buf.as_mut_ptr().cast());
        }
        for v in &mut extra_vals {
            arg_ptrs.push((v as *mut i32).cast());
        }
        arg_ptrs.push((&mut stream_val as *mut *mut c_void).cast());
        arg_ptrs.push((&mut ret_val as *mut i32).cast());

        // SAFETY: All `arg_ptrs` point to live, properly aligned stack/Vec buffers for the duration of the call,
        // matching the parsed CuTe-DSL `export_to_c` `__mlir_ciface_*` ABI.
        unsafe { (self.entry)(arg_ptrs.as_mut_ptr(), arg_ptrs.len() as i32) };
        if ret_val != 0 {
            return Err((
                SLEEK_FFI_ERR_DISPATCH,
                format!("{}: kernel entry returned error code {ret_val}", self.manifest.program),
            ));
        }

        self.dispatch_count.fetch_add(1, Ordering::Relaxed);
        if let Some(res_slot) = result {
            *res_slot = TVMFFIAny::none();
        }
        Ok(())
    }

    /// Test-only helper to corrupt the in-memory seal and verify pre-dispatch refusal.
    #[cfg(test)]
    pub(crate) fn tamper_seal_for_test(&mut self) {
        self.verified_digest = "0000000000000000000000000000000000000000000000000000000000000000".to_string();
    }
}

impl Drop for VerifiedKernelHandle {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if !self.lib_handle.is_null() {
            // SAFETY: `self.lib_handle` was opened by `dlopen` and is uniquely owned by this handle.
            unsafe { libc::dlclose(self.lib_handle) };
            self.lib_handle = std::ptr::null_mut();
        }
    }
}

pub fn check_ok_code(code: i32) -> bool {
    code == SLEEK_FFI_OK
}
