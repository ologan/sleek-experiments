// SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//! Canonical C-ABI definitions for `apache/tvm-ffi` (`v0.1.x`) and DLPack (`1.0+`).

use std::ffi::c_void;

// ---------------------------------------------------------------------------
// DLPack 1.0+ C ABI
// ---------------------------------------------------------------------------

pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;
pub const K_DL_CUDA_HOST: i32 = 3;
pub const K_DL_CUDA_MANAGED: i32 = 13;

pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_OPAQUE_HANDLE: u8 = 3;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BOOL: u8 = 6;
pub const K_DL_FLOAT8_E4M3FN: u8 = 10;
pub const K_DL_FLOAT8_E5M2: u8 = 12;
pub const K_DL_FLOAT8_E8M0FNU: u8 = 14;
pub const K_DL_FLOAT4_E2M1FN: u8 = 17;

pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;
pub const DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED: u64 = 1 << 2;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

impl DLDevice {
    pub const fn cpu() -> Self {
        Self {
            device_type: K_DL_CPU,
            device_id: 0,
        }
    }

    pub const fn cuda(device_id: i32) -> Self {
        Self {
            device_type: K_DL_CUDA,
            device_id,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

impl DLDataType {
    pub const fn new(code: u8, bits: u8, lanes: u16) -> Self {
        Self { code, bits, lanes }
    }

    pub const BF16: Self = Self::new(K_DL_BFLOAT, 16, 1);
    pub const F16: Self = Self::new(K_DL_FLOAT, 16, 1);
    pub const F32: Self = Self::new(K_DL_FLOAT, 32, 1);
    pub const F64: Self = Self::new(K_DL_FLOAT, 64, 1);
    pub const I8: Self = Self::new(K_DL_INT, 8, 1);
    pub const I32: Self = Self::new(K_DL_INT, 32, 1);
    pub const I64: Self = Self::new(K_DL_INT, 64, 1);
    pub const U8: Self = Self::new(K_DL_UINT, 8, 1);
    pub const BOOL: Self = Self::new(K_DL_BOOL, 8, 1);
    pub const F8_E4M3FN: Self = Self::new(K_DL_FLOAT8_E4M3FN, 8, 1);
    pub const F8_E5M2: Self = Self::new(K_DL_FLOAT8_E5M2, 8, 1);
    pub const F8_E8M0FNU: Self = Self::new(K_DL_FLOAT8_E8M0FNU, 8, 1);
    pub const F4_E2M1FN: Self = Self::new(K_DL_FLOAT4_E2M1FN, 4, 1);

    /// Map canonical DLPack dtype to Sleek Schema-8 manifest dtype string.
    pub fn to_sleek_name(&self) -> Result<&'static str, String> {
        if self.lanes != 1 {
            return Err(format!("unsupported DLDataType lanes={} (expected 1)", self.lanes));
        }
        match (self.code, self.bits) {
            (K_DL_BFLOAT, 16) => Ok("bfloat16"),
            (K_DL_FLOAT, 16) => Ok("float16"),
            (K_DL_FLOAT, 32) => Ok("float32"),
            (K_DL_FLOAT, 64) => Ok("float64"),
            (K_DL_INT, 8) => Ok("int8"),
            (K_DL_INT, 16) => Ok("int16"),
            (K_DL_INT, 32) => Ok("int32"),
            (K_DL_INT, 64) => Ok("int64"),
            (K_DL_UINT, 8) => Ok("uint8"),
            (K_DL_BOOL, 8) => Ok("bool"),
            (K_DL_FLOAT8_E4M3FN, 8) => Ok("float8_e4m3fn"),
            (K_DL_FLOAT8_E5M2, 8) => Ok("float8_e5m2"),
            (K_DL_FLOAT8_E8M0FNU, 8) => Ok("float8_e8m0fnu"),
            (K_DL_FLOAT4_E2M1FN, 4) => Ok("float4_e2m1fn"),
            _ => Err(format!(
                "unsupported DLDataType(code={}, bits={}, lanes={})",
                self.code, self.bits, self.lanes
            )),
        }
    }

    pub const fn element_bits(&self) -> usize {
        (self.bits as usize) * (self.lanes as usize)
    }

    pub const fn itemsize_bytes(&self) -> usize {
        let bits = self.element_bits();
        bits.div_ceil(8)
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

impl DLManagedTensorVersioned {
    pub const fn is_read_only(&self) -> bool {
        (self.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0
    }
}

// ---------------------------------------------------------------------------
// Apache TVM-FFI v0.1.x C ABI
// ---------------------------------------------------------------------------

pub const TVM_FFI_ABI_VERSION: u32 = 0x0001_0000; // v0.1.x

pub const K_TVM_FFI_NONE: i32 = 0;
pub const K_TVM_FFI_INT: i32 = 1;
pub const K_TVM_FFI_BOOL: i32 = 2;
pub const K_TVM_FFI_FLOAT: i32 = 3;
pub const K_TVM_FFI_OPAQUE_PTR: i32 = 4;
pub const K_TVM_FFI_DATA_TYPE: i32 = 5;
pub const K_TVM_FFI_DEVICE: i32 = 6;
pub const K_TVM_FFI_DLTENSOR_PTR: i32 = 7;
pub const K_TVM_FFI_RAW_STR: i32 = 8;
pub const K_TVM_FFI_BYTE_ARRAY_PTR: i32 = 9;
pub const K_TVM_FFI_OBJECT_RVALUE_REF: i32 = 10;
pub const K_TVM_FFI_SMALL_STR: i32 = 11;
pub const K_TVM_FFI_SMALL_BYTES: i32 = 12;
pub const K_TVM_FFI_STATIC_OBJECT_BEGIN: i32 = 64;
pub const K_TVM_FFI_TENSOR: i32 = 70;

/// Optional Sleek read-only propagation bit inside `TVMFFIAny::zero_padding` for `kTVMFFIDLTensorPtr`.
pub const SLEEK_TVMFFI_ARG_FLAG_READ_ONLY: u32 = 1 << 0;

/// Load-time policy flag permitting CPU `DLTensor`s (for non-GPU unit-test / mock `.so` harnesses).
pub const SLEEK_TVMFFI_LOAD_FLAG_ALLOW_CPU: u32 = 1 << 0;

/// Standard TVM-FFI return codes (0 = success, non-zero = error with TLS message).
pub const SLEEK_FFI_OK: i32 = 0;
pub const SLEEK_FFI_ERR_INVALID_ARG: i32 = -1;
pub const SLEEK_FFI_ERR_SCHEMA3: i32 = -2;
pub const SLEEK_FFI_ERR_MANIFEST: i32 = -3;
pub const SLEEK_FFI_ERR_READ_ONLY: i32 = -4;
pub const SLEEK_FFI_ERR_LOAD: i32 = -5;
pub const SLEEK_FFI_ERR_DISPATCH: i32 = -6;
pub const SLEEK_FFI_ERR_PANIC: i32 = -7;

#[repr(C)]
#[derive(Copy, Clone)]
pub union TVMFFIAnyPayload {
    pub v_int64: i64,
    pub v_uint64: u64,
    pub v_float64: f64,
    pub v_ptr: *mut c_void,
    pub v_dtype: DLDataType,
    pub v_device: DLDevice,
    pub v_bytes: [u8; 8],
}

/// Canonical 16-byte `apache/tvm-ffi` `v0.1.x` tagged union value.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct TVMFFIAny {
    pub type_index: i32,
    pub zero_padding: u32,
    pub payload: TVMFFIAnyPayload,
}

impl TVMFFIAny {
    pub const fn none() -> Self {
        Self {
            type_index: K_TVM_FFI_NONE,
            zero_padding: 0,
            payload: TVMFFIAnyPayload { v_int64: 0 },
        }
    }

    pub const fn from_int(v: i64) -> Self {
        Self {
            type_index: K_TVM_FFI_INT,
            zero_padding: 0,
            payload: TVMFFIAnyPayload { v_int64: v },
        }
    }

    pub const fn from_opaque_ptr(ptr: *mut c_void) -> Self {
        Self {
            type_index: K_TVM_FFI_OPAQUE_PTR,
            zero_padding: 0,
            payload: TVMFFIAnyPayload { v_ptr: ptr },
        }
    }

    pub const fn from_dltensor_ptr(ptr: *mut DLTensor) -> Self {
        Self {
            type_index: K_TVM_FFI_DLTENSOR_PTR,
            zero_padding: 0,
            payload: TVMFFIAnyPayload {
                v_ptr: ptr.cast::<c_void>(),
            },
        }
    }

    pub const fn from_dltensor_readonly(ptr: *const DLTensor) -> Self {
        Self {
            type_index: K_TVM_FFI_DLTENSOR_PTR,
            zero_padding: SLEEK_TVMFFI_ARG_FLAG_READ_ONLY,
            payload: TVMFFIAnyPayload {
                v_ptr: ptr.cast::<c_void>().cast_mut(),
            },
        }
    }

    /// Wrap a DLPack 1.0+ `DLManagedTensorVersioned`, propagating `DLPACK_FLAG_BITMASK_READ_ONLY`.
    ///
    /// # Safety
    /// If `managed` is non-null, it must point to a valid, initialized `DLManagedTensorVersioned`
    /// that outlives the resulting `TVMFFIAny`.
    pub unsafe fn from_dl_managed_tensor_versioned(managed: *const DLManagedTensorVersioned) -> Self {
        if managed.is_null() {
            return Self::none();
        }
        // SAFETY: Caller guarantees `managed` is non-null and valid for reads.
        let m = unsafe { &*managed };
        let ro_flag = if m.is_read_only() {
            SLEEK_TVMFFI_ARG_FLAG_READ_ONLY
        } else {
            0
        };
        // SAFETY: Computing pointer to `dl_tensor` field inside valid `DLManagedTensorVersioned`.
        let dlt_ptr = unsafe { std::ptr::addr_of!((*managed).dl_tensor) };
        Self {
            type_index: K_TVM_FFI_DLTENSOR_PTR,
            zero_padding: ro_flag,
            payload: TVMFFIAnyPayload {
                v_ptr: dlt_ptr.cast::<c_void>().cast_mut(),
            },
        }
    }

    pub const fn is_read_only_dltensor(&self) -> bool {
        self.type_index == K_TVM_FFI_DLTENSOR_PTR
            && (self.zero_padding & SLEEK_TVMFFI_ARG_FLAG_READ_ONLY) != 0
    }
}

/// Canonical `apache/tvm-ffi` `v0.1.x` type-erased C entrypoint function pointer.
pub type TVMFFISafeCallType = unsafe extern "C" fn(
    handle: *mut c_void,
    args: *const TVMFFIAny,
    num_args: i32,
    result: *mut TVMFFIAny,
) -> i32;
