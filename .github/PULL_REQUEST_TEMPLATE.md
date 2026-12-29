## Summary

<!-- Briefly describe what this PR changes and why. -->

Closes #

## Verification

<!-- Commands run and key results. -->

## Checklist

- [ ] `cargo fmt --all -- --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` pass.
- [ ] `cargo test --release --workspace` passes (including `EMPQP_FORCE_SCALAR=1` when touching numerical/SIMD code).
- [ ] Workspace crates remain zero-external-dependency and portable (no `-C target-cpu=native` or unguarded `mul_add`).
- [ ] Python tests (`pytest bindings/python`) and affected examples / docs are updated and verified.
