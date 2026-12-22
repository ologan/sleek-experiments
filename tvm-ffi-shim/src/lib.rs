// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Optional outer `apache/tvm-ffi` (`v0.1.x`) C-ABI bridge for Sleek verified kernel artifacts.
//!
//! Preserves Sleek's strict clean-room verification boundary:
//!   - **Zero PTX / `.so` mutation:** consumes the exact `export_to_c` `.so` + `.h` + Schema-8
//!     `.manifest.json` + Schema-3 verification record produced by Sleek.
//!   - **Fail-loud pre-dispatch gating:** enforces Schema-3 digest & target compatibility at load
//!     time and before every `TVMFFISafeCallType` call, plus Schema-8 dtype, 16-byte alignment,
//!     contiguous/outer-stride, extent, non-aliasing, and DLPack 1.0+ read-only output checks.
//!   - **Zero unsafe UB:** all C-ABI entrypoints validate null pointers, array lengths, and catch
//!     panics across FFI boundaries via `std::panic::catch_unwind`.

pub mod abi;
pub mod header;
pub mod json;
pub mod loader;
pub mod manifest;
pub mod schema3;
pub mod sha256;

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

use crate::abi::{
    DLManagedTensorVersioned, SLEEK_FFI_ERR_INVALID_ARG, SLEEK_FFI_ERR_PANIC, SLEEK_FFI_OK,
    SLEEK_TVMFFI_LOAD_FLAG_ALLOW_CPU, TVM_FFI_ABI_VERSION, TVMFFIAny, TVMFFISafeCallType,
};
use crate::loader::{
    LoadOptions, VerifiedKernelHandle, clear_last_error, last_error_ptr, set_last_error,
};

unsafe fn cstr_required<'a>(ptr: *const c_char, field: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{field}: null C string pointer"));
    }
    // SAFETY: Caller guarantees non-null `ptr` points to a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{field}: invalid UTF-8: {e}"))?;
    if s.is_empty() {
        return Err(format!("{field}: empty string"));
    }
    Ok(s)
}

unsafe fn cstr_optional<'a>(ptr: *const c_char, field: &str) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `ptr` points to a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{field}: invalid UTF-8: {e}"))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s))
    }
}

/// Return packed `apache/tvm-ffi` ABI version (`0x0001_0000` for `v0.1.x`).
#[unsafe(no_mangle)]
pub extern "C" fn sleek_tvm_ffi_abi_version() -> u32 {
    TVM_FFI_ABI_VERSION
}

/// Return thread-local NUL-terminated last error string (empty string if last call succeeded).
#[unsafe(no_mangle)]
pub extern "C" fn sleek_tvm_ffi_last_error() -> *const c_char {
    last_error_ptr()
}

/// Convert a DLPack 1.0+ `DLManagedTensorVersioned*` into a `TVMFFIAny` propagating read-only flags.
///
/// # Safety
/// If `managed` is non-null, it must point to a valid `DLManagedTensorVersioned` outliving the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sleek_tvm_ffi_from_dlpack_versioned(
    managed: *const DLManagedTensorVersioned,
) -> TVMFFIAny {
    // SAFETY: Delegating with identical safety contract to `TVMFFIAny::from_dl_managed_tensor_versioned`.
    unsafe { TVMFFIAny::from_dl_managed_tensor_versioned(managed) }
}

struct ParsedCreatePaths {
    so_path: String,
    header_path: String,
    manifest_path: String,
    schema3_path: String,
    device_arch: String,
    expected_so_sha256: Option<String>,
}

/// Factory loading and verifying a Sleek artifact bundle (`.so` + `.h` + Schema-8 manifest + Schema-3 record).
///
/// On success writes an opaque handle pointer into `*out_handle` and returns `0` (`SLEEK_FFI_OK`).
/// On failure sets TLS error (`sleek_tvm_ffi_last_error()`) and returns a non-zero error code.
///
/// # Safety
/// All required C string pointers (`so_path`, `header_path`, `manifest_path`, `schema3_record_path`,
/// `device_arch`) must be valid NUL-terminated UTF-8 strings; `expected_so_sha256` may be NULL;
/// `out_handle` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sleek_tvm_ffi_create_handle(
    so_path: *const c_char,
    header_path: *const c_char,
    manifest_path: *const c_char,
    schema3_record_path: *const c_char,
    device_arch: *const c_char,
    expected_so_sha256: *const c_char,
    sm_count: i32,
    load_flags: u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    let res = std::panic::catch_unwind(|| {
        clear_last_error();
        if out_handle.is_null() {
            set_last_error("sleek_tvm_ffi_create_handle: out_handle is null");
            return SLEEK_FFI_ERR_INVALID_ARG;
        }
        // SAFETY: Output pointer is checked non-null; initialize to null before fallible work.
        unsafe { *out_handle = std::ptr::null_mut() };

        let parse_inputs = || -> Result<ParsedCreatePaths, String> {
            // SAFETY: Caller contract guarantees valid NUL-terminated C strings.
            let so_path = unsafe { cstr_required(so_path, "so_path") }?.to_string();
            let header_path = unsafe { cstr_required(header_path, "header_path") }?.to_string();
            let manifest_path = unsafe { cstr_required(manifest_path, "manifest_path") }?.to_string();
            let schema3_path = unsafe { cstr_required(schema3_record_path, "schema3_record_path") }?.to_string();
            let device_arch = unsafe { cstr_required(device_arch, "device_arch") }?.to_string();
            let expected_so_sha256 =
                unsafe { cstr_optional(expected_so_sha256, "expected_so_sha256") }?.map(String::from);
            Ok(ParsedCreatePaths {
                so_path,
                header_path,
                manifest_path,
                schema3_path,
                device_arch,
                expected_so_sha256,
            })
        };

        let parsed = match parse_inputs() {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return SLEEK_FFI_ERR_INVALID_ARG;
            }
        };

        let opts = LoadOptions {
            device_arch: parsed.device_arch,
            sm_count: sm_count.max(1),
            device_count: 1,
            expected_norm: None,
            expected_bag: None,
            expected_so_sha256: parsed.expected_so_sha256,
            allow_cpu_tensors: (load_flags & SLEEK_TVMFFI_LOAD_FLAG_ALLOW_CPU) != 0,
        };

        match VerifiedKernelHandle::load_from_paths(
            Path::new(&parsed.so_path),
            Path::new(&parsed.header_path),
            Path::new(&parsed.manifest_path),
            Path::new(&parsed.schema3_path),
            &opts,
        ) {
            Ok(handle) => {
                let raw = Box::into_raw(Box::new(handle)).cast::<c_void>();
                // SAFETY: `out_handle` verified non-null above.
                unsafe { *out_handle = raw };
                SLEEK_FFI_OK
            }
            Err((code, msg)) => {
                set_last_error(msg);
                code
            }
        }
    });

    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error("internal panic inside sleek_tvm_ffi_create_handle");
            SLEEK_FFI_ERR_PANIC
        }
    }
}

/// Canonical `apache/tvm-ffi` `v0.1.x` `TVMFFISafeCallType` entrypoint for a verified Sleek handle.
///
/// Validates Schema-3 digest seal, Schema-8 manifest contract (dtype, alignment, strides, extents,
/// aliasing), and DLPack 1.0+ read-only output flags BEFORE dispatching to the verified `.so` symbol.
///
/// # Safety
/// `handle` must be a live handle created by `sleek_tvm_ffi_create_handle`. `args` must be valid
/// for reading `num_args` `TVMFFIAny` entries when `num_args > 0`. `result`, if non-null, must be
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sleek_tvm_ffi_safe_call(
    handle: *mut c_void,
    args: *const TVMFFIAny,
    num_args: i32,
    result: *mut TVMFFIAny,
) -> i32 {
    let res = std::panic::catch_unwind(|| {
        clear_last_error();
        if handle.is_null() {
            set_last_error("sleek_tvm_ffi_safe_call: handle is null");
            return SLEEK_FFI_ERR_INVALID_ARG;
        }
        if num_args < 0 {
            set_last_error(format!("sleek_tvm_ffi_safe_call: negative num_args={num_args}"));
            return SLEEK_FFI_ERR_INVALID_ARG;
        }
        if num_args > 0 && args.is_null() {
            set_last_error("sleek_tvm_ffi_safe_call: args pointer is null for num_args > 0");
            return SLEEK_FFI_ERR_INVALID_ARG;
        }
        // SAFETY: `handle` is non-null and created by `sleek_tvm_ffi_create_handle` (`Box::into_raw`).
        let kh = unsafe { &*handle.cast::<VerifiedKernelHandle>() };
        let arg_slice: &[TVMFFIAny] = if num_args == 0 {
            &[]
        } else {
            // SAFETY: `args` verified non-null and `num_args > 0` per TVM-FFI C ABI.
            unsafe { std::slice::from_raw_parts(args, num_args as usize) }
        };
        let res_opt = if result.is_null() {
            None
        } else {
            // SAFETY: `result` verified non-null and writable per TVM-FFI C ABI.
            Some(unsafe { &mut *result })
        };
        match kh.safe_call(arg_slice, res_opt) {
            Ok(()) => SLEEK_FFI_OK,
            Err((code, msg)) => {
                set_last_error(msg);
                code
            }
        }
    });

    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error("internal panic inside sleek_tvm_ffi_safe_call");
            SLEEK_FFI_ERR_PANIC
        }
    }
}

/// Export the canonical `TVMFFISafeCallType` function pointer for a live verified handle.
///
/// # Safety
/// `handle` must be non-null (from `sleek_tvm_ffi_create_handle`) and `out_fn` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sleek_tvm_ffi_get_entrypoint(
    handle: *const c_void,
    out_fn: *mut Option<TVMFFISafeCallType>,
) -> i32 {
    clear_last_error();
    if handle.is_null() || out_fn.is_null() {
        set_last_error("sleek_tvm_ffi_get_entrypoint: handle or out_fn is null");
        return SLEEK_FFI_ERR_INVALID_ARG;
    }
    // SAFETY: `out_fn` verified non-null.
    unsafe { *out_fn = Some(sleek_tvm_ffi_safe_call) };
    SLEEK_FFI_OK
}

/// Destroy a handle allocated by `sleek_tvm_ffi_create_handle` and close its `.so` handle.
///
/// # Safety
/// `handle` must either be null (no-op) or a live pointer returned by `sleek_tvm_ffi_create_handle`
/// that has not yet been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sleek_tvm_ffi_destroy_handle(handle: *mut c_void) -> i32 {
    clear_last_error();
    if handle.is_null() {
        return SLEEK_FFI_OK;
    }
    // SAFETY: Caller transfers exclusive ownership of the Box created in `sleek_tvm_ffi_create_handle`.
    let boxed = unsafe { Box::from_raw(handle.cast::<VerifiedKernelHandle>()) };
    drop(boxed);
    SLEEK_FFI_OK
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::mem::{align_of, offset_of, size_of};
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::abi::{
        DLDataType, DLDevice, DLManagedTensorVersioned, DLPackVersion, DLTensor,
        DLPACK_FLAG_BITMASK_READ_ONLY, K_TVM_FFI_DLTENSOR_PTR, K_TVM_FFI_NONE,
        SLEEK_FFI_ERR_MANIFEST, SLEEK_FFI_ERR_READ_ONLY, SLEEK_FFI_ERR_SCHEMA3,
    };
    use crate::loader::last_error_string;
    use crate::schema3::{Schema3Error, Schema3Record, target_matches_device};
    use crate::sha256::{sha256_file, sha256_hex};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sleek_tvm_ffi_test_{tag}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    const MOCK_HEADER: &str = r#"
typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} mock_gemm_Tensor_a_t;

typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} mock_gemm_Tensor_b_t;

typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} mock_gemm_Tensor_c_t;

void _mlir_mock_gemm_cuda_init(void **);
void _mlir_mock_gemm_cuda_load_to_device(void **);
void _mlir_mock_gemm__mlir_ciface_entry_sym(void **args, int32_t num_args);
static inline int32_t cute_dsl_mock_gemm_wrapper(
    mock_gemm_Kernel_Module_t *module,
    mock_gemm_Tensor_a_t *a,
    mock_gemm_Tensor_b_t *b,
    mock_gemm_Tensor_c_t *c,
    int32_t max_active_clusters,
    cudaStream_t stream
) {
    return 0;
}
"#;

    const MOCK_MANIFEST: &str = r#"{
  "manifest_schema": 8,
  "program": "mock_gemm",
  "family": "gemm",
  "arguments": [
    {"name": "a", "kind": "data", "role": "input", "dtype": "float32", "element_bits": 32, "dims": ["M", "K"], "contiguous": "K", "align": 16},
    {"name": "b", "kind": "data", "role": "input", "dtype": "float32", "element_bits": 32, "dims": ["N", "K"], "contiguous": "K", "align": 16},
    {"name": "c", "kind": "data", "role": "output", "dtype": "float32", "element_bits": 32, "dims": ["M", "N"], "contiguous": "N", "align": 16}
  ],
  "extents": [
    {"dim": "M", "gemm_dim": "M", "multiple": 1, "why": "any extent"},
    {"dim": "N", "gemm_dim": "N", "multiple": 4, "why": "16B f32 rows"},
    {"dim": "K", "gemm_dim": "K", "multiple": 4, "why": "16B f32 rows"}
  ],
  "launch_arguments": [
    {"name": "max_active_clusters", "type": "int32"},
    {"name": "stream", "type": "cudaStream_t"}
  ]
}"#;

    const MOCK_C_SRC: &str = r#"
#include <stdint.h>
#include <stddef.h>

typedef struct {
    void *data;
    int32_t dynamic_shapes[3];
    int64_t dynamic_strides[2];
} TensorDescC;

typedef struct {
    void ***library;
    int32_t *ret;
} InitArgsC;

typedef struct {
    void ***library;
    int32_t *device_id;
    int32_t *ret;
} LoadArgsC;

static int32_t g_mock_lib_token = 0x51EE;

void _mlir_mock_gemm_cuda_init(void **raw) {
    InitArgsC *a = (InitArgsC *)raw;
    if (a->library && *(a->library)) {
        **(a->library) = (void *)&g_mock_lib_token;
    }
    *(a->ret) = 0;
}

void _mlir_mock_gemm_cuda_load_to_device(void **raw) {
    LoadArgsC *a = (LoadArgsC *)raw;
    *(a->ret) = 0;
}

void _mlir_mock_gemm__mlir_ciface_entry_sym(void **args, int32_t num_args) {
    if (num_args < 6) {
        return;
    }
    TensorDescC *ta = (TensorDescC *)args[0];
    TensorDescC *tb = (TensorDescC *)args[1];
    TensorDescC *tc = (TensorDescC *)args[2];
    int32_t *ret = (int32_t *)args[num_args - 1];

    int32_t M = ta->dynamic_shapes[0];
    int32_t K = ta->dynamic_shapes[1];
    int32_t N = tb->dynamic_shapes[0];
    int64_t sa0 = ta->dynamic_strides[0];
    int64_t sb0 = tb->dynamic_strides[0];
    int64_t sc0 = tc->dynamic_strides[0];

    const float *fa = (const float *)ta->data;
    const float *fb = (const float *)tb->data;
    float *fc = (float *)tc->data;

    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += fa[m * sa0 + k] * fb[n * sb0 + k];
            }
            fc[m * sc0 + n] = acc;
        }
    }
    *ret = 0;
}
"#;

    fn make_schema3_json(program: &str, target: &str, class: &str, pass: bool, so_sha256: Option<&str>) -> String {
        let sha_field = match so_sha256 {
            Some(s) => format!(",\n  \"so_sha256\": \"{s}\""),
            None => String::new(),
        };
        format!(
            r#"{{
  "schema": 3,
  "program": "{program}",
  "target": "{target}",
  "class": "{class}",
  "deterministic": true,
  "norm": "aed798bcdea4ccca",
  "bag": "75e565205ee08c62",
  "numeric_hash": "b125288f962e2d5b"{sha_field},
  "verified": {{
    "oracle": "exact: float64 oracle parity",
    "pass": {pass}
  }}
}}"#
        )
    }

    fn compile_mock_so(dir: &Path) -> PathBuf {
        let c_path = dir.join("mock_gemm.c");
        let so_path = dir.join("libmock_gemm.so");
        std::fs::write(&c_path, MOCK_C_SRC).expect("write mock C source");
        let status = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-O2",
                c_path.to_str().expect("c_path utf8"),
                "-o",
                so_path.to_str().expect("so_path utf8"),
            ])
            .status()
            .expect("invoke cc to compile mock .so");
        assert!(status.success(), "cc failed compiling mock .so");
        so_path
    }

    #[repr(align(64))]
    struct AlignedF32Buf<const N: usize>([f32; N]);

    #[test]
    fn test_tvm_ffi_and_dlpack_abi_layouts() {
        assert_eq!(size_of::<DLPackVersion>(), 8);
        assert_eq!(size_of::<DLDevice>(), 8);
        assert_eq!(align_of::<DLDevice>(), 4);
        assert_eq!(offset_of!(DLDevice, device_type), 0);
        assert_eq!(offset_of!(DLDevice, device_id), 4);

        assert_eq!(size_of::<DLDataType>(), 4);
        assert_eq!(align_of::<DLDataType>(), 2);
        assert_eq!(offset_of!(DLDataType, code), 0);
        assert_eq!(offset_of!(DLDataType, bits), 1);
        assert_eq!(offset_of!(DLDataType, lanes), 2);

        assert_eq!(size_of::<DLTensor>(), 48);
        assert_eq!(align_of::<DLTensor>(), 8);
        assert_eq!(offset_of!(DLTensor, data), 0);
        assert_eq!(offset_of!(DLTensor, device), 8);
        assert_eq!(offset_of!(DLTensor, ndim), 16);
        assert_eq!(offset_of!(DLTensor, dtype), 20);
        assert_eq!(offset_of!(DLTensor, shape), 24);
        assert_eq!(offset_of!(DLTensor, strides), 32);
        assert_eq!(offset_of!(DLTensor, byte_offset), 40);

        assert_eq!(size_of::<DLManagedTensorVersioned>(), 80);
        assert_eq!(offset_of!(DLManagedTensorVersioned, flags), 24);
        assert_eq!(offset_of!(DLManagedTensorVersioned, dl_tensor), 32);

        assert_eq!(size_of::<TVMFFIAny>(), 16);
        assert_eq!(align_of::<TVMFFIAny>(), 8);
        assert_eq!(offset_of!(TVMFFIAny, type_index), 0);
        assert_eq!(offset_of!(TVMFFIAny, zero_padding), 4);
        assert_eq!(offset_of!(TVMFFIAny, payload), 8);

        assert_eq!(sleek_tvm_ffi_abi_version(), TVM_FFI_ABI_VERSION);
        let _fn_ptr: TVMFFISafeCallType = sleek_tvm_ffi_safe_call;
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_schema3_verification_gating() {
        // Exact vs family target matching
        assert!(target_matches_device("sm_120a", "sm_120a"));
        assert!(!target_matches_device("sm_120a", "sm_100a"));
        assert!(target_matches_device("sm_100f", "sm_100a"));
        assert!(target_matches_device("sm_100f", "sm_103a"));
        assert!(!target_matches_device("sm_103f", "sm_100a"));
        assert!(!target_matches_device("sm_100f", "sm_120a"));

        // Reject unsupported schema
        let bad_schema = make_schema3_json("mock_gemm", "sm_120a", "exact", true, None)
            .replace("\"schema\": 3", "\"schema\": 2");
        assert!(matches!(
            Schema3Record::from_json_str(&bad_schema),
            Err(Schema3Error::UnsupportedSchema(2))
        ));

        // Reject non-launchable "compiled" class
        let compiled_only = make_schema3_json("mock_gemm", "sm_120a", "compiled", true, None);
        assert!(matches!(
            Schema3Record::from_json_str(&compiled_only),
            Err(Schema3Error::InvalidClass(_))
        ));

        // Reject verified.pass == false
        let failed = make_schema3_json("mock_gemm", "sm_120a", "bound", false, None);
        assert!(matches!(
            Schema3Record::from_json_str(&failed),
            Err(Schema3Error::NotVerified(_))
        ));

        // Binding check catches target mismatch and SHA-256 tamper
        let valid = Schema3Record::from_json_str(&make_schema3_json(
            "mock_gemm",
            "sm_100f",
            "exact",
            true,
            Some("deadbeef"),
        ))
        .expect("valid schema3 record");

        assert!(valid
            .verify_binding("mock_gemm", "sm_103a", None, None, Some("deadbeef"), "deadbeef")
            .is_ok());
        assert!(matches!(
            valid.verify_binding("mock_gemm", "sm_120a", None, None, Some("deadbeef"), "deadbeef"),
            Err(Schema3Error::TargetMismatch { .. })
        ));
        assert!(matches!(
            valid.verify_binding("mock_gemm", "sm_100a", None, None, Some("deadbeef"), "cafebabe"),
            Err(Schema3Error::DigestMismatch(_))
        ));
    }

    #[test]
    fn test_mock_so_end_to_end_dispatch_and_contract_rejections() {
        let dir = unique_tmp_dir("e2e");
        let so_path = compile_mock_so(&dir);
        let actual_sha = sha256_file(&so_path).expect("hash mock .so");

        let hdr_path = dir.join("mock_gemm.h");
        let mf_path = dir.join("mock_gemm.manifest.json");
        let s3_path = dir.join("mock_gemm.schema3.json");
        std::fs::write(&hdr_path, MOCK_HEADER).unwrap();
        std::fs::write(&mf_path, MOCK_MANIFEST).unwrap();
        std::fs::write(
            &s3_path,
            make_schema3_json("mock_gemm", "sm_120a", "exact", true, Some(&actual_sha)),
        )
        .unwrap();

        let c_so = CString::new(so_path.to_str().unwrap()).unwrap();
        let c_hdr = CString::new(hdr_path.to_str().unwrap()).unwrap();
        let c_mf = CString::new(mf_path.to_str().unwrap()).unwrap();
        let c_s3 = CString::new(s3_path.to_str().unwrap()).unwrap();
        let c_arch = CString::new("sm_120a").unwrap();
        let c_sha_ok = CString::new(actual_sha.as_str()).unwrap();
        let c_sha_bad = CString::new("0000000000000000000000000000000000000000000000000000000000000000").unwrap();

        // 1. Tampered expected SHA-256 MUST fail before dlopen/dispatch!
        let mut bad_handle: *mut c_void = std::ptr::null_mut();
        let rc_bad = unsafe {
            sleek_tvm_ffi_create_handle(
                c_so.as_ptr(),
                c_hdr.as_ptr(),
                c_mf.as_ptr(),
                c_s3.as_ptr(),
                c_arch.as_ptr(),
                c_sha_bad.as_ptr(),
                1,
                SLEEK_TVMFFI_LOAD_FLAG_ALLOW_CPU,
                &mut bad_handle,
            )
        };
        assert_eq!(rc_bad, SLEEK_FFI_ERR_SCHEMA3);
        assert!(bad_handle.is_null());
        assert!(last_error_string().contains("SHA-256 mismatch"));

        // 2. Valid load via C factory + fetch TVMFFISafeCallType entrypoint
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc_ok = unsafe {
            sleek_tvm_ffi_create_handle(
                c_so.as_ptr(),
                c_hdr.as_ptr(),
                c_mf.as_ptr(),
                c_s3.as_ptr(),
                c_arch.as_ptr(),
                c_sha_ok.as_ptr(),
                1,
                SLEEK_TVMFFI_LOAD_FLAG_ALLOW_CPU,
                &mut handle,
            )
        };
        assert_eq!(rc_ok, SLEEK_FFI_OK, "create_handle failed: {}", last_error_string());
        assert!(!handle.is_null());

        let mut entry_opt: Option<TVMFFISafeCallType> = None;
        let rc_ep = unsafe { sleek_tvm_ffi_get_entrypoint(handle, &mut entry_opt) };
        assert_eq!(rc_ep, SLEEK_FFI_OK);
        let entry_fn = entry_opt.expect("entrypoint populated");

        // Prepare M=2, N=4, K=4 aligned buffers: C = A @ B^T
        let mut a_buf = AlignedF32Buf([1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, -1.0]);
        let mut b_buf = AlignedF32Buf([
            1.0, 0.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, 0.0, // row 1
            1.0, 1.0, 1.0, 1.0, // row 2
            2.0, -1.0, 0.5, 0.5, // row 3
        ]);
        let mut c_buf = AlignedF32Buf([0.0f32; 8]);

        let mut a_shape = [2i64, 4];
        let mut a_strides = [4i64, 1];
        let mut b_shape = [4i64, 4];
        let mut b_strides = [4i64, 1];
        let mut c_shape = [2i64, 4];
        let mut c_strides = [4i64, 1];

        let mut dlt_a = DLTensor {
            data: a_buf.0.as_mut_ptr().cast(),
            device: DLDevice::cpu(),
            ndim: 2,
            dtype: DLDataType::F32,
            shape: a_shape.as_mut_ptr(),
            strides: a_strides.as_mut_ptr(),
            byte_offset: 0,
        };
        let mut dlt_b = DLTensor {
            data: b_buf.0.as_mut_ptr().cast(),
            device: DLDevice::cpu(),
            ndim: 2,
            dtype: DLDataType::F32,
            shape: b_shape.as_mut_ptr(),
            strides: b_strides.as_mut_ptr(),
            byte_offset: 0,
        };
        let mut dlt_c = DLTensor {
            data: c_buf.0.as_mut_ptr().cast(),
            device: DLDevice::cpu(),
            ndim: 2,
            dtype: DLDataType::F32,
            shape: c_shape.as_mut_ptr(),
            strides: c_strides.as_mut_ptr(),
            byte_offset: 0,
        };

        // 3. Valid dispatch through TVMFFISafeCallType!
        // Also verify read-only input via DLManagedTensorVersioned IS accepted!
        let managed_a_ro = DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 0 },
            manager_ctx: std::ptr::null_mut(),
            deleter: None,
            flags: DLPACK_FLAG_BITMASK_READ_ONLY,
            dl_tensor: dlt_a,
        };
        let any_a_ro = unsafe { sleek_tvm_ffi_from_dlpack_versioned(&managed_a_ro) };
        assert_eq!(any_a_ro.type_index, K_TVM_FFI_DLTENSOR_PTR);
        assert!(any_a_ro.is_read_only_dltensor());

        let args = [
            any_a_ro,
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c),
        ];
        let mut result = TVMFFIAny::from_int(999);
        let rc_call = unsafe { entry_fn(handle, args.as_ptr(), args.len() as i32, &mut result) };
        assert_eq!(rc_call, SLEEK_FFI_OK, "safe_call failed: {}", last_error_string());
        assert_eq!(result.type_index, K_TVM_FFI_NONE);

        // Verify mock .so computed exact C = A @ B^T:
        // Row 0: [1, 2, 1+2+3+4=10, 2-2+1.5+2=3.5]
        // Row 1: [2, 0, 2+0+1-1=2, 4-0+0.5-0.5=4.0]
        assert_eq!(c_buf.0, [1.0, 2.0, 10.0, 3.5, 2.0, 0.0, 2.0, 4.0]);

        // 4. Reject read-only DLManagedTensorVersioned passed to OUTPUT slot!
        let managed_c_ro = DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 0 },
            manager_ctx: std::ptr::null_mut(),
            deleter: None,
            flags: DLPACK_FLAG_BITMASK_READ_ONLY,
            dl_tensor: dlt_c,
        };
        let bad_ro_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            unsafe { sleek_tvm_ffi_from_dlpack_versioned(&managed_c_ro) },
        ];
        let rc_ro = unsafe { entry_fn(handle, bad_ro_args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_ro, SLEEK_FFI_ERR_READ_ONLY);
        assert!(last_error_string().contains("read-only"));

        // 5. Reject bad strides (non-unit contiguous stride) BEFORE calling .so!
        let mut bad_strides = [1i64, 2];
        let mut dlt_a_bad_stride = dlt_a;
        dlt_a_bad_stride.strides = bad_strides.as_mut_ptr();
        let bad_stride_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a_bad_stride),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c),
        ];
        let rc_stride = unsafe { entry_fn(handle, bad_stride_args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_stride, SLEEK_FFI_ERR_MANIFEST);
        assert!(last_error_string().contains("contiguous"));

        // 6. Reject misaligned pointer (byte_offset = 4 -> not 16-byte aligned)!
        let mut dlt_a_unaligned = dlt_a;
        dlt_a_unaligned.byte_offset = 4;
        let bad_align_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a_unaligned),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c),
        ];
        let rc_align = unsafe { entry_fn(handle, bad_align_args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_align, SLEEK_FFI_ERR_MANIFEST);
        assert!(last_error_string().contains("16-byte aligned"));

        // 7. Reject wrong dtype (bfloat16 instead of float32)!
        let mut dlt_b_bad_dt = dlt_b;
        dlt_b_bad_dt.dtype = DLDataType::BF16;
        let bad_dt_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b_bad_dt),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c),
        ];
        let rc_dt = unsafe { entry_fn(handle, bad_dt_args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_dt, SLEEK_FFI_ERR_MANIFEST);
        assert!(last_error_string().contains("expected dtype float32"));

        // 8. Reject output aliasing (output C overlaps input A without in_place permission)!
        let mut dlt_c_aliased = dlt_c;
        dlt_c_aliased.data = dlt_a.data;
        let aliased_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c_aliased),
        ];
        let rc_alias = unsafe { entry_fn(handle, aliased_args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_alias, SLEEK_FFI_ERR_MANIFEST);
        assert!(last_error_string().contains("overlap"));

        // 9. Accept DLPack NULL strides (compact row-major) + optional trailing stream pointer!
        let mut dlt_a_compact = dlt_a;
        dlt_a_compact.strides = std::ptr::null_mut();
        c_buf.0.fill(0.0);
        let compact_args = [
            TVMFFIAny::from_dltensor_ptr(&mut dlt_a_compact),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_b),
            TVMFFIAny::from_dltensor_ptr(&mut dlt_c),
            TVMFFIAny::from_opaque_ptr(std::ptr::null_mut()),
        ];
        let rc_compact = unsafe { entry_fn(handle, compact_args.as_ptr(), 4, &mut result) };
        assert_eq!(rc_compact, SLEEK_FFI_OK, "compact dispatch failed: {}", last_error_string());
        assert_eq!(c_buf.0, [1.0, 2.0, 10.0, 3.5, 2.0, 0.0, 2.0, 4.0]);

        // 10. Reject null handle / negative num_args / null args safely without UB!
        assert_eq!(
            unsafe { entry_fn(std::ptr::null_mut(), args.as_ptr(), 3, &mut result) },
            SLEEK_FFI_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { entry_fn(handle, args.as_ptr(), -1, &mut result) },
            SLEEK_FFI_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { entry_fn(handle, std::ptr::null(), 3, &mut result) },
            SLEEK_FFI_ERR_INVALID_ARG
        );

        // 11. Reject in-memory Schema-3 seal corruption BEFORE dispatch!
        let kh_mut = unsafe { &mut *handle.cast::<VerifiedKernelHandle>() };
        assert_eq!(kh_mut.dispatch_count(), 2);
        kh_mut.tamper_seal_for_test();
        let rc_tamper = unsafe { entry_fn(handle, args.as_ptr(), 3, &mut result) };
        assert_eq!(rc_tamper, SLEEK_FFI_ERR_SCHEMA3);
        assert_eq!(kh_mut.dispatch_count(), 2); // Never dispatched!

        // Clean destroy
        assert_eq!(unsafe { sleek_tvm_ffi_destroy_handle(handle) }, SLEEK_FFI_OK);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dlpack_blackwell_fp8_fp4_dtype_mapping() {
        assert_eq!(DLDataType::BF16.to_sleek_name().unwrap(), "bfloat16");
        assert_eq!(DLDataType::F8_E4M3FN.to_sleek_name().unwrap(), "float8_e4m3fn");
        assert_eq!(DLDataType::F8_E5M2.to_sleek_name().unwrap(), "float8_e5m2");
        assert_eq!(DLDataType::F8_E8M0FNU.to_sleek_name().unwrap(), "float8_e8m0fnu");
        assert_eq!(DLDataType::F4_E2M1FN.to_sleek_name().unwrap(), "float4_e2m1fn");
        assert_eq!(DLDataType::F4_E2M1FN.element_bits(), 4);
        assert_eq!(DLDataType::F4_E2M1FN.itemsize_bytes(), 1);
        assert!(DLDataType::new(crate::abi::K_DL_FLOAT, 32, 4).to_sleek_name().is_err());
    }
}
