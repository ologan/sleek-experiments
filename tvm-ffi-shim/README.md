# `sleek-tvm-ffi`

Optional outer **`apache/tvm-ffi` (`v0.1.x`)** C-ABI bridge for Sleek verified kernel objects (`export_to_c` `.so` + `.h` + Schema-8 `.manifest.json` + Schema-3 verification record).

## Design Principles

1. **Zero PTX or binary mutation:** Sleek's core runtime and `crates/sleek-host-verify` keep `export_to_c` objects as the canonical verified artifacts. This standalone outer crate wraps already-verified `.so` objects without recompiling them with `--enable-tvm-ffi`.
2. **Strict Schema-3 + Schema-8 gating before dispatch:**
   - At load time (`sleek_tvm_ffi_create_handle`), computes SHA-256 of the `.so`, verifies the Schema-3 record (`schema == 3`, launchable class in `{exact, exact-on-product, bound, attested, contract}`, `verified.pass == true`, `norm`/`bag` fingerprints, and `target_matches_device`), and seals a content-bound verification digest.
   - Before every `TVMFFISafeCallType` invocation (`sleek_tvm_ffi_safe_call`), re-checks the Schema-3 digest seal and validates every incoming `DLTensor` / `DLManagedTensorVersioned` argument against the Schema-8 manifest: dtype, 16-byte alignment, contiguous & outer stride byte multiples, extent divisibility, output non-aliasing, and DLPack 1.0+ `DLPACK_FLAG_BITMASK_READ_ONLY` rejection on output buffers.
3. **Standalone & zero-bloat:** Isolated `[workspace]` depending only on `libc = "0.2"`, producing both `rlib` and `cdylib` (`libsleek_tvm_ffi.so`).

## Exported C-ABI Symbols

- `sleek_tvm_ffi_abi_version() -> u32`
- `sleek_tvm_ffi_create_handle(so_path, header_path, manifest_path, schema3_record_path, device_arch, expected_so_sha256, sm_count, load_flags, out_handle) -> i32`
- `sleek_tvm_ffi_get_entrypoint(handle, out_fn: *mut TVMFFISafeCallType) -> i32`
- `sleek_tvm_ffi_safe_call(handle, args: *const TVMFFIAny, num_args, result: *mut TVMFFIAny) -> i32`
- `sleek_tvm_ffi_from_dlpack_versioned(managed: *const DLManagedTensorVersioned) -> TVMFFIAny`
- `sleek_tvm_ffi_destroy_handle(handle) -> i32`
- `sleek_tvm_ffi_last_error() -> *const c_char`

## Verification

```bash
/data/agent/gpu_gate/gpu_gate.py --cpu-only --cpus 4 -- \
  cargo test --manifest-path crates/sleek-tvm-ffi/Cargo.toml

/data/agent/gpu_gate/gpu_gate.py --cpu-only --cpus 4 -- \
  cargo clippy --manifest-path crates/sleek-tvm-ffi/Cargo.toml --all-targets -- -D warnings
```
