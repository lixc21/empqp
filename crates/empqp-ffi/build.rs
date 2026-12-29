//! Build script for `empqp-ffi`: sets a clean Linux ELF `DT_SONAME` on the `cdylib` artifact
//! without affecting `staticlib`, `rlib`, macOS, or Windows builds.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=EMPQP_FFI_SONAME");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let soname = env::var("EMPQP_FFI_SONAME")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "libempqp_ffi.so".to_string());
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,{soname}");
    }
}
