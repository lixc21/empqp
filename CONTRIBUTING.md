# Contributing to empQP

Contributions are welcome via GitHub issues and pull requests.

## Repository Rules

1. **Zero external Rust dependencies:** Workspace crates under `crates/*` depend only on `std` and sibling crates. Keep `empqp-verify` independent of `empqp-offline` so verification stays separate and the publish DAG stays acyclic (each crate depends only on crates to its left: `empqp-core` ← `empqp-online` ← `empqp-verify` ← `empqp-offline` ← `empqp-codegen-c` ← `empqp-cuda` ← `empqp-ffi` ← `empqp-cli`).
2. **Portable SIMD builds:** Do not hardcode `-C target-cpu=native` in build files. Guard hardware FMA/NEON intrinsics with explicit `#[target_feature(...)]` or `#[cfg(...)]` attributes so release binaries remain portable across CPUs.
3. **MSRV 1.89:** All crates and tests must build cleanly on Rust 1.89 with warnings denied (`cargo clippy --locked --workspace --all-targets -- -D warnings`).

## Local Test Commands

### Rust

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --release --workspace
cargo test --locked --release --doc --workspace
EMPQP_FORCE_SCALAR=1 cargo test --locked --release --workspace
cargo run --locked --release -p empqp-offline --example quickstart
```

### C99 API & CMake

```bash
cargo build --locked --release -p empqp-ffi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Linux, also run `examples/c/quickstart.c` and `examples/c/codegen_c99.c` under `-fsanitize=address,undefined` with `ASAN_OPTIONS=detect_leaks=1` when modifying `empqp-ffi`.

### Python & Wheels

```bash
cargo build --locked --release -p empqp-ffi
pip install -e "bindings/python[dev,viz]"
EMPQP_LIB_DIR="$PWD/target/release" pytest -v bindings/python
```

### CUDA Changes

When updating `empqp-cuda`, build with `EMPQP_CUDA_STATIC_CUDART=1` so `libempqp_cuda.so` links `cudart` statically without embedded `RPATH`/`RUNPATH`, lock GPU clocks when timing, and report GPU model, driver, and CUDA toolkit versions.

## License

By contributing, you agree that your contributions will be licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (see [`LICENSE`](LICENSE)).
