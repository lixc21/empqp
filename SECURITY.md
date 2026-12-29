# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `1.0.x` | Yes |
| `< 1.0` | No |

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories instead of opening a public issue:

- https://github.com/lixc21/empqp/security/advisories/new

Include the affected crate or binding, version or commit SHA, a minimal reproducer (such as a malformed `.mpqpbin`/`.empqpsol` file or sanitizer trace), and the observed impact. Maintainers aim to respond within 7 days.

## Scope

- **C99 FFI (`empqp-ffi`)**: Public C entry points catch Rust panics and validate pointers, dimensions, and finite inputs. Callers remain responsible for sizing output buffers and not freeing handles while another thread is using them.
- **Binary parsers (`.mpqpbin` / `.empqpsol`)**: Loaders validate headers, bounds, and IEEE 802.3 CRC32 checksums before solving (when stored `crc32 != 0`; a stored checksum of `0` disables the check, and CRC32 detects accidental corruption rather than adversarial tampering). Any crash, out-of-bounds read, integer overflow, or unbounded allocation triggered by malformed input is in scope.
- **Generated C99 controllers (`empqp-codegen-c`)**: Generated code is designed to be zero-heap, zero-recursion, and strictly bounds-checked. Undefined behavior or out-of-bounds access in generated C99 is in scope.
- **CUDA runtime (`empqp-cuda`)**: Enforces fixed device limits (`p <= 32`, `n <= 32`, active constraints per region `<= 64`, tree depth `<= 256`) and rejects larger inputs cleanly.
