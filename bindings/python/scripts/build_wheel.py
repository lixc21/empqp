#!/usr/bin/env python3
"""Build a self-contained platform wheel for the ``empqp`` Python bindings.

Stages the compiled native ``empqp_ffi`` shared library (and optionally ``empqp_cuda``)
into ``bindings/python/empqp/_libs/``, invokes ``pip wheel`` / ``setuptools`` without
network access, verifies that the wheel embeds the native shared library, and cleans up
staged binaries unless ``--keep-staged`` is passed.
"""

from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import dataclass
import hashlib
import importlib.metadata
import importlib.util
import io
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import zipfile


LICENSE_FILENAMES: tuple[str, ...] = ("LICENSE",)
EXPECTED_LICENSE_EXPRESSION = "LicenseRef-MITNC-1.0"

# PEP 599 / PEP 600 allowed baseline Linux system shared libraries for manylinux wheels.
MANYLINUX_ALLOWED_LIBS: frozenset[str] = frozenset(
    {
        "libc.so.6",
        "libm.so.6",
        "libdl.so.2",
        "librt.so.1",
        "libpthread.so.0",
        "libgcc_s.so.1",
        "libstdc++.so.6",
        "libutil.so.1",
        "libresolv.so.2",
        "libnsl.so.1",
        "libcrypt.so.1",
        "ld-linux-x86-64.so.2",
        "ld-linux-aarch64.so.1",
        "ld-linux.so.2",
    }
)

_FORBIDDEN_CUDART_RE = re.compile(r"(?:^|/)(?:lib)?cudart[^/]*\.(?:so(?:\.\d+)*|dll|dylib)$", re.IGNORECASE)
_ELF_NEEDED_RE = re.compile(r"\(NEEDED\)\s+[^\[\n]*\[([^\]]+)\]")
_ELF_RPATH_RE = re.compile(r"\((?:RPATH|RUNPATH)\)\s+[^\[\n]*\[([^\]]+)\]")
_ELF_VER_NAME_RE = re.compile(r"\bName:\s*([A-Za-z0-9_.-]+)")
_GLIBC_VER_RE = re.compile(r"^GLIBC_(\d+(?:\.\d+)+)$")
_GLIBCXX_VER_RE = re.compile(r"^GLIBCXX_(\d+(?:\.\d+)+)$")
_MANYLINUX_PEP600_RE = re.compile(r"^manylinux_(\d+)_(\d+)_([a-z0-9_]+)$")
_MANYLINUX_LEGACY_MAP: dict[str, tuple[int, int]] = {
    "manylinux1": (2, 5),
    "manylinux2010": (2, 12),
    "manylinux2014": (2, 17),
}


@dataclass(frozen=True)
class ElfAuditReport:
    path: Path
    machine_arch: str | None
    needed: tuple[str, ...]
    rpaths: tuple[str, ...]
    glibc_versions: tuple[tuple[int, ...], ...]
    has_glibc_private: bool
    glibcxx_versions: tuple[tuple[int, ...], ...]

    @property
    def max_glibc(self) -> tuple[int, int] | None:
        if not self.glibc_versions:
            return None
        return max((v[0], v[1]) for v in self.glibc_versions)


def normalize_plat_tag(plat_name: str) -> str:
    """Normalize a platform name to a PEP 425 wheel platform tag (e.g. win_amd64, linux_x86_64)."""
    tag = re.sub(r"[^A-Za-z0-9_]+", "_", plat_name.strip()).strip("_").lower()
    if not tag or tag == "any":
        raise ValueError(f"Platform wheel requires a concrete platform tag, got {plat_name!r}")
    return tag


def _normalize_linux_arch(raw_arch: str) -> str:
    arch = re.sub(r"[^a-z0-9_]+", "_", raw_arch.strip().lower()).strip("_")
    if arch in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if arch in ("arm64", "aarch64"):
        return "aarch64"
    return arch or "x86_64"


def parse_readelf_header_arch(text: str) -> str | None:
    """Extract normalized Linux wheel architecture from `readelf -h -W` output."""
    for line in text.splitlines():
        if "Machine:" not in line:
            continue
        val = line.split("Machine:", 1)[1].strip().lower()
        if "x86-64" in val or "x86_64" in val or "amd64" in val:
            return "x86_64"
        if "aarch64" in val or "arm64" in val:
            return "aarch64"
        if "80386" in val or "i386" in val:
            return "i686"
        if "powerpc64" in val or "ppc64" in val:
            return "ppc64le"
        if "s/390" in val or "s390" in val:
            return "s390x"
        if "risc-v" in val or "riscv" in val:
            return "riscv64"
    return None


def parse_readelf_dynamic(text: str) -> tuple[list[str], list[str]]:
    """Parse `(NEEDED)` libraries and `(RPATH|RUNPATH)` entries from `readelf -d -W` output."""
    needed: list[str] = []
    rpaths: list[str] = []
    for line in text.splitlines():
        m_need = _ELF_NEEDED_RE.search(line)
        if m_need:
            needed.append(m_need.group(1).strip())
            continue
        m_rp = _ELF_RPATH_RE.search(line)
        if m_rp:
            rpaths.append(m_rp.group(1).strip())
    return needed, rpaths


def parse_readelf_version_info(
    text: str,
) -> tuple[list[tuple[int, ...]], bool, list[tuple[int, ...]]]:
    """Parse GLIBC / GLIBCXX required symbol versions from `readelf --version-info -W` output."""
    glibc_versions: set[tuple[int, ...]] = set()
    glibcxx_versions: set[tuple[int, ...]] = set()
    has_glibc_private = False
    in_version_needs = False

    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^Version\s+needs\s+section\b", stripped):
            in_version_needs = True
            continue
        if re.match(r"^Version\s+(?:symbols|definition)\s+section\b", stripped):
            in_version_needs = False
            continue
        if stripped.startswith("No version information found"):
            in_version_needs = False
            continue
        if not in_version_needs:
            continue
        for m in _ELF_VER_NAME_RE.finditer(line):
            tok = m.group(1)
            if tok == "GLIBC_PRIVATE":
                has_glibc_private = True
                continue
            m_glibc = _GLIBC_VER_RE.match(tok)
            if m_glibc:
                glibc_versions.add(tuple(int(part) for part in m_glibc.group(1).split(".")))
                continue
            m_cxx = _GLIBCXX_VER_RE.match(tok)
            if m_cxx:
                glibcxx_versions.add(tuple(int(part) for part in m_cxx.group(1).split(".")))
    return sorted(glibc_versions), has_glibc_private, sorted(glibcxx_versions)


def inspect_elf_binary(lib_path: Path) -> ElfAuditReport:
    """Inspect a Linux ELF shared library using `readelf`."""
    readelf = shutil.which("readelf")
    if not readelf:
        raise RuntimeError(
            "`readelf` (from binutils) is required for ELF / manylinux inspection but was not found in PATH."
        )
    c_env = {**os.environ, "LC_ALL": "C"}
    hdr = subprocess.run(
        [readelf, "-h", "-W", str(lib_path)],
        check=True,
        capture_output=True,
        text=True,
        env=c_env,
    ).stdout
    dyn = subprocess.run(
        [readelf, "-d", "-W", str(lib_path)],
        check=True,
        capture_output=True,
        text=True,
        env=c_env,
    ).stdout
    ver = subprocess.run(
        [readelf, "--version-info", "-W", str(lib_path)],
        check=True,
        capture_output=True,
        text=True,
        env=c_env,
    ).stdout

    machine_arch = parse_readelf_header_arch(hdr)
    needed, rpaths = parse_readelf_dynamic(dyn)
    glibc_vers, has_private, glibcxx_vers = parse_readelf_version_info(ver)
    return ElfAuditReport(
        path=lib_path,
        machine_arch=machine_arch,
        needed=tuple(needed),
        rpaths=tuple(rpaths),
        glibc_versions=tuple(glibc_vers),
        has_glibc_private=has_private,
        glibcxx_versions=tuple(glibcxx_vers),
    )


def parse_manylinux_tag(plat_tag: str) -> tuple[int, int, str] | None:
    """Parse a PEP 600 or legacy manylinux platform tag into `(glibc_major, glibc_minor, arch)`."""
    norm = normalize_plat_tag(plat_tag)
    m = _MANYLINUX_PEP600_RE.match(norm)
    if m:
        return int(m.group(1)), int(m.group(2)), m.group(3)
    for prefix, (maj, minor) in _MANYLINUX_LEGACY_MAP.items():
        if norm.startswith(f"{prefix}_"):
            arch = norm[len(prefix) + 1 :]
            if arch:
                return maj, minor, arch
    return None


def infer_manylinux_tag(
    reports: list[ElfAuditReport],
    *,
    arch_fallback: str | None = None,
) -> tuple[str, tuple[int, int] | None]:
    """Infer the exact minimum PEP 600 `manylinux_<maj>_<min>_<arch>` tag from ELF reports."""
    arches = {r.machine_arch for r in reports if r.machine_arch}
    if len(arches) > 1:
        raise RuntimeError(
            f"Staged ELF libraries have mismatched architectures: {sorted(arches)}"
        )
    arch = next(iter(arches), None) or _normalize_linux_arch(arch_fallback or platform.machine())
    max_glibc: tuple[int, int] | None = None
    for rep in reports:
        mg = rep.max_glibc
        if mg is not None and (max_glibc is None or mg > max_glibc):
            max_glibc = mg
    eff_glibc = max((2, 17), max_glibc) if max_glibc is not None else (2, 17)
    return f"manylinux_{eff_glibc[0]}_{eff_glibc[1]}_{arch}", max_glibc


def validate_elf_reports(
    reports: list[ElfAuditReport],
    *,
    plat_tag: str,
    strict_manylinux: bool = False,
) -> tuple[str, tuple[int, int] | None]:
    """Validate staged Linux ELF libraries against RPATH, libcudart, and manylinux contracts."""
    inferred_tag, max_glibc = infer_manylinux_tag(reports)
    target_manylinux = parse_manylinux_tag(plat_tag)
    enforce_manylinux = strict_manylinux or (target_manylinux is not None)

    for rep in reports:
        if rep.rpaths:
            raise RuntimeError(
                f"Refusing to bundle {rep.path}: ELF binary contains forbidden RPATH/RUNPATH "
                f"entries: {', '.join(rep.rpaths)}. Rebuild without host RPATH "
                "(for CUDA, ensure `EMPQP_CUDA_STATIC_CUDART=1`)."
            )
        bad_cudart = [lib for lib in rep.needed if _FORBIDDEN_CUDART_RE.search(lib)]
        if bad_cudart:
            raise RuntimeError(
                f"Refusing to bundle {rep.path}: ELF binary dynamically links forbidden CUDA "
                f"runtime library ({', '.join(bad_cudart)}). Rebuild with `EMPQP_CUDA_STATIC_CUDART=1`."
            )
        if enforce_manylinux:
            if rep.has_glibc_private:
                raise RuntimeError(
                    f"Refusing to bundle {rep.path}: ELF binary references forbidden GLIBC_PRIVATE symbols."
                )
            disallowed = [lib for lib in rep.needed if lib not in MANYLINUX_ALLOWED_LIBS]
            if disallowed:
                raise RuntimeError(
                    f"Refusing to bundle {rep.path}: non-manylinux DT_NEEDED library(s) found: "
                    f"{', '.join(disallowed)} (allowed baseline: {', '.join(sorted(MANYLINUX_ALLOWED_LIBS))})."
                )
            if target_manylinux is not None:
                t_maj, t_min, t_arch = target_manylinux
                if rep.machine_arch and rep.machine_arch != t_arch:
                    raise RuntimeError(
                        f"Platform tag {plat_tag} targets arch {t_arch!r}, but {rep.path.name} "
                        f"is compiled for {rep.machine_arch!r}."
                    )
                if rep.max_glibc is not None and rep.max_glibc > (t_maj, t_min):
                    raise RuntimeError(
                        f"Binary {rep.path.name} requires GLIBC_{rep.max_glibc[0]}.{rep.max_glibc[1]}, "
                        f"which exceeds requested platform tag {plat_tag} (GLIBC_{t_maj}.{t_min}). "
                        f"Use `--plat-name {inferred_tag}` (or `--auto-manylinux`), or build inside "
                        f"a manylinux_{t_maj}_{t_min}_{t_arch} container."
                    )

    return inferred_tag, max_glibc


def _format_elf_audit_summary(
    reports: list[ElfAuditReport],
    inferred_tag: str,
    max_glibc: tuple[int, int] | None,
    chosen_tag: str,
) -> str:
    lines = ["Linux ELF / manylinux audit:"]
    for rep in reports:
        mg_str = f"GLIBC_{rep.max_glibc[0]}.{rep.max_glibc[1]}" if rep.max_glibc else "none"
        cxx_str = (
            f", max GLIBCXX={'.'.join(str(x) for x in rep.glibcxx_versions[-1])}"
            if rep.glibcxx_versions
            else ""
        )
        lines.append(
            f"  - {rep.path.name}: arch={rep.machine_arch or 'unknown'}, max_glibc={mg_str}{cxx_str}, "
            f"rpath=0, needed=[{', '.join(rep.needed)}]"
        )
    mg_all = f"GLIBC_{max_glibc[0]}.{max_glibc[1]}" if max_glibc else "none"
    lines.append(
        f"  => Max required GLIBC: {mg_all}; minimum compliant manylinux tag: {inferred_tag} "
        f"(wheel tag: {chosen_tag})"
    )
    return "\n".join(lines)


def _find_auditwheel_cmd() -> list[str] | None:
    exe = shutil.which("auditwheel")
    if exe:
        return [exe]
    if importlib.util.find_spec("auditwheel") is not None:
        return [sys.executable, "-m", "auditwheel"]
    return None


def run_auditwheel_show(whl_path: Path, *, strict_tag: str | None = None) -> bool:
    """Run `auditwheel show` on `whl_path` when auditwheel is installed.

    Returns True if auditwheel ran and succeeded, False if auditwheel is not installed.
    """
    cmd = _find_auditwheel_cmd()
    if cmd is None:
        print(
            "Note: `auditwheel` is not installed; skipping auditwheel report "
            "(install with `pip install auditwheel`).",
            file=sys.stderr,
        )
        return False

    proc = subprocess.run(
        [*cmd, "show", str(whl_path)],
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    print(f"--- auditwheel show {whl_path.name} ---")
    print(output.rstrip())
    if proc.returncode != 0:
        raise RuntimeError(f"`auditwheel show {whl_path.name}` failed with exit code {proc.returncode}")

    if strict_tag is not None:
        target = parse_manylinux_tag(strict_tag)
        m = re.search(r'consistent with the following platform tag:\s*"([^"]+)"', output)
        if target is not None and m is not None:
            reported_tag = m.group(1).strip()
            reported = parse_manylinux_tag(reported_tag)
            if reported is None:
                raise RuntimeError(
                    f"auditwheel reported wheel is only consistent with {reported_tag!r}, "
                    f"not requested {strict_tag!r}"
                )
            if reported[2] != target[2]:
                raise RuntimeError(
                    f"auditwheel reported wheel arch {reported[2]!r} ({reported_tag!r}), "
                    f"which does not match requested arch {target[2]!r} ({strict_tag!r})"
                )
            if (reported[0], reported[1]) > (target[0], target[1]):
                raise RuntimeError(
                    f"auditwheel reported minimum compliant tag {reported_tag!r}, "
                    f"which is newer than requested tag {strict_tag!r}"
                )
    return True


def _check_setuptools_pep639() -> None:
    """Fail fast with an actionable message if setuptools < 77 (PEP 639 requirement)."""
    try:
        ver_str = importlib.metadata.version("setuptools")
    except importlib.metadata.PackageNotFoundError:
        return
    m = re.match(r"^(\d+)", ver_str.strip())
    if m and int(m.group(1)) < 77:
        raise RuntimeError(
            f"setuptools {ver_str} is too old for PEP 639 license metadata in pyproject.toml "
            "(requires setuptools>=77). Upgrade via `pip install 'setuptools>=77'`."
        )


def default_plat_tag() -> str:
    """Return the host PEP 425 platform tag for bundling native shared libraries."""
    tag = normalize_plat_tag(sysconfig.get_platform())
    if sys.platform == "darwin":
        if tag.endswith("_universal2"):
            arch = re.sub(r"[^a-z0-9_]+", "_", platform.machine().strip().lower()).strip("_")
            if arch in ("arm64", "aarch64"):
                arch = "arm64"
            elif arch in ("x86_64", "amd64"):
                arch = "x86_64"
            if arch:
                tag = f"{tag[: -len('_universal2')]}_{arch}"
        m = re.match(r"^macosx_(\d+)_(\d+)_(arm64|x86_64)$", tag)
        if m:
            major = int(m.group(1))
            minor = int(m.group(2))
            arch = m.group(3)
            if arch == "arm64":
                tag = f"macosx_{max(major, 11)}_0_arm64"
            elif major >= 11:
                tag = f"macosx_{major}_0_x86_64"
            else:
                tag = f"macosx_{major}_{minor}_x86_64"
    return tag


def _update_metadata_for_licenses(data: bytes, license_names: list[str]) -> bytes:
    """Update `.dist-info/METADATA` with Core Metadata 2.4 `License-File` headers (PEP 639)."""
    if not license_names:
        return data
    text = data.decode("utf-8").replace("\r\n", "\n")
    if "\n\n" in text:
        header_part, body_part = text.split("\n\n", 1)
    else:
        header_part, body_part = text.rstrip("\n"), ""

    header_lines = header_part.splitlines()
    out_headers: list[str] = []
    existing_license_files: set[str] = set()
    saw_meta_ver = False

    for line in header_lines:
        if line.startswith("Metadata-Version:"):
            saw_meta_ver = True
            ver_str = line.split(":", 1)[1].strip()
            try:
                ver_tuple = tuple(int(x) for x in ver_str.split("."))
            except ValueError:
                ver_tuple = (0, 0)
            if ver_tuple < (2, 4):
                out_headers.append("Metadata-Version: 2.4")
            else:
                out_headers.append(line)
        else:
            if line.startswith("License-File:"):
                existing_license_files.add(line.split(":", 1)[1].strip())
            out_headers.append(line)

    if not saw_meta_ver:
        out_headers.insert(0, "Metadata-Version: 2.4")

    for name in license_names:
        if name not in existing_license_files:
            out_headers.append(f"License-File: {name}")
            existing_license_files.add(name)

    rebuilt = "\n".join(out_headers) + "\n"
    if body_part:
        rebuilt += "\n" + body_part
        if not rebuilt.endswith("\n"):
            rebuilt += "\n"
    return rebuilt.encode("utf-8")


def _retag_platform_wheel(
    whl_path: Path,
    plat_tag: str,
    license_entries: list[tuple[str, bytes]] | None = None,
) -> Path:
    """Retag a built wheel to `py3-none-<plat_tag>` with `Root-Is-Purelib: false`, bundled licenses, and valid RECORD."""
    parts = whl_path.stem.split("-")
    if len(parts) < 5:
        raise RuntimeError(f"Unexpected wheel filename format: {whl_path.name}")
    dist_ver = "-".join(parts[:-3])
    expected_tag = f"py3-none-{plat_tag}"
    target_path = whl_path.with_name(f"{dist_ver}-{expected_tag}.whl")
    tmp_path = whl_path.with_name(f".{target_path.name}.tmp")

    entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    wheel_member: str | None = None
    metadata_member: str | None = None
    record_member: str | None = None

    with zipfile.ZipFile(whl_path, "r") as zf:
        for info in zf.infolist():
            data = zf.read(info.filename)
            if info.filename.endswith(".dist-info/WHEEL"):
                wheel_member = info.filename
            elif info.filename.endswith(".dist-info/METADATA"):
                metadata_member = info.filename
            elif info.filename.endswith(".dist-info/RECORD"):
                record_member = info.filename
            entries.append((info, data))

    if wheel_member is None or metadata_member is None or record_member is None:
        raise RuntimeError(f"Wheel {whl_path.name} is missing .dist-info/WHEEL, METADATA, or RECORD")

    dist_info_dir = wheel_member.rsplit("/", 1)[0]
    lic_list = list(license_entries or [])
    lic_member_names = {f"{dist_info_dir}/licenses/{name}" for name, _ in lic_list}

    updated_entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    for info, data in entries:
        if info.filename == record_member or info.filename in lic_member_names:
            continue
        if info.filename == wheel_member:
            lines = data.decode("utf-8").splitlines()
            out_lines: list[str] = []
            saw_purelib = False
            saw_tag = False
            for line in lines:
                if line.startswith("Root-Is-Purelib:"):
                    out_lines.append("Root-Is-Purelib: false")
                    saw_purelib = True
                elif line.startswith("Tag:"):
                    if not saw_tag:
                        out_lines.append(f"Tag: {expected_tag}")
                        saw_tag = True
                else:
                    out_lines.append(line)
            if not saw_purelib:
                out_lines.append("Root-Is-Purelib: false")
            if not saw_tag:
                out_lines.append(f"Tag: {expected_tag}")
            data = ("\n".join(out_lines) + "\n").encode("utf-8")
        elif info.filename == metadata_member and lic_list:
            data = _update_metadata_for_licenses(data, [name for name, _ in lic_list])
        updated_entries.append((info, data))

    for name, lic_bytes in lic_list:
        lic_info = zipfile.ZipInfo(f"{dist_info_dir}/licenses/{name}")
        lic_info.compress_type = zipfile.ZIP_DEFLATED
        lic_info.external_attr = 0o644 << 16
        updated_entries.append((lic_info, lic_bytes))

    rec_buf = io.StringIO()
    writer = csv.writer(rec_buf, lineterminator="\n")
    for info, data in updated_entries:
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow([info.filename, f"sha256={digest}", str(len(data))])
    writer.writerow([record_member, "", ""])
    record_bytes = rec_buf.getvalue().encode("utf-8")

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
            for info, data in updated_entries:
                out_zf.writestr(info, data)
            out_zf.writestr(record_member, record_bytes)
        if whl_path != target_path and whl_path.exists():
            whl_path.unlink()
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return target_path


def platform_lib_name(stem: str) -> str:
    if sys.platform.startswith("win"):
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


CUDA_KERNEL_BINARY_MARKERS: tuple[bytes, ...] = (
    b"kernel_eval_batch",
    b"k_fill_status_from_reg",
)


def _verify_cuda_binary_not_stub(lib_path: Path) -> None:
    """Reject CPU-stub `empqp_cuda` binaries built without `--features cuda`.

    Real `--features cuda` builds compile `cuda/empqp_eval.cu` and
    `cuda/empqp_pareto_slim.cu` with `nvcc`, which embeds the runtime
    `__cudaRegisterFunction` kernel name literals in `.rodata`/`.rdata`
    across Linux ELF and Windows PE (even when stripped or statically linked
    against `cudart_static`). CPU stub builds skip `nvcc` and never contain
    these markers.
    """
    missing = set(CUDA_KERNEL_BINARY_MARKERS)
    overlap = max(len(m) for m in missing) - 1
    tail = b""
    with lib_path.open("rb") as fh:
        while missing:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            buf = tail + chunk
            for marker in list(missing):
                if marker in buf:
                    missing.remove(marker)
            tail = buf[-overlap:] if overlap > 0 else b""
    if missing:
        missing_str = ", ".join(sorted(m.decode("ascii") for m in missing))
        raise RuntimeError(
            f"Refusing to bundle {lib_path}: compiled without CUDA kernels "
            f"(CPU stub detected; missing CUDA kernel registration marker(s): {missing_str}). "
            "Rebuild with `cargo build --release -p empqp-cuda --features cuda` "
            "(recommended: set `EMPQP_CUDA_STATIC_CUDART=1`) or re-run without `--no-build`."
        )


def _maybe_strip_shared_lib(lib_path: Path) -> None:
    """Strip debug/local symbols from a staged shared library while preserving dynamic exports."""
    strip_exe = shutil.which("strip")
    if not strip_exe:
        return
    if sys.platform.startswith("linux"):
        cmd = [strip_exe, "--strip-unneeded", str(lib_path)]
    elif sys.platform == "darwin":
        cmd = [strip_exe, "-x", str(lib_path)]
    else:
        return
    subprocess.run(cmd, check=True)


def _load_license_entries(repo_root: Path, pkg_root: Path) -> list[tuple[str, bytes]]:
    entries: list[tuple[str, bytes]] = []
    for lic_name in LICENSE_FILENAMES:
        pkg_lic = pkg_root / lic_name
        repo_lic = repo_root / lic_name
        if pkg_lic.is_file() and repo_lic.is_file():
            pkg_bytes = pkg_lic.read_bytes()
            repo_bytes = repo_lic.read_bytes()
            if pkg_bytes != repo_bytes:
                raise RuntimeError(
                    f"License mismatch between {pkg_lic} and {repo_lic}; keep them byte-identical."
                )
            entries.append((lic_name, pkg_bytes))
        elif pkg_lic.is_file():
            entries.append((lic_name, pkg_lic.read_bytes()))
        elif repo_lic.is_file():
            entries.append((lic_name, repo_lic.read_bytes()))
        else:
            raise FileNotFoundError(
                f"Required license file missing: checked {pkg_lic} and {repo_lic}"
            )
    return entries


def _clean_setuptools_artifacts(py_root: Path) -> None:
    """Remove setuptools intermediate `build/` and `*.egg-info` directories."""
    targets = [py_root / "build", *py_root.glob("*.egg-info")]
    for target in targets:
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)


def find_built_lib(repo_root: Path, profile: str, stem: str) -> Path:
    name = platform_lib_name(stem)
    candidates = [
        repo_root / "target" / profile / name,
        repo_root / "crates" / stem.replace("_", "-") / "target" / profile / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    pkg = stem.replace("_", "-")
    profile_flag = " --release" if profile == "release" else ""
    if stem == "empqp_cuda":
        hint = (
            f"Run `cargo build{profile_flag} -p empqp-cuda --features cuda` first "
            "(recommended: set `EMPQP_CUDA_STATIC_CUDART=1` for portable wheels "
            "without a build-host `libcudart.so` rpath)."
        )
    else:
        hint = f"Run `cargo build{profile_flag} -p {pkg}` first."
    raise FileNotFoundError(
        f"Native library {name} not found under {repo_root / 'target' / profile}. {hint}"
    )


def build_wheel(
    *,
    repo_root: Path,
    profile: str = "release",
    out_dir: Path | None = None,
    build_ffi: bool = True,
    include_cuda: bool = False,
    keep_staged: bool = False,
    plat_name: str | None = None,
    auto_manylinux: bool = False,
    check_manylinux: bool = False,
    run_auditwheel: bool = False,
) -> Path:
    py_root = repo_root / "bindings" / "python"
    pkg_dir = py_root / "empqp"
    libs_dir = pkg_dir / "_libs"
    dist_dir = out_dir if out_dir is not None else (py_root / "dist")
    dist_dir.mkdir(parents=True, exist_ok=True)

    _check_setuptools_pep639()

    explicit_plat = plat_name.strip() if plat_name is not None else None
    if explicit_plat is not None and explicit_plat.lower() in ("manylinux", "auto-manylinux", "auto_manylinux"):
        auto_manylinux = True
        explicit_plat = None

    if auto_manylinux and explicit_plat is not None:
        raise ValueError("Cannot combine `--auto-manylinux` with an explicit `--plat-name`")
    if auto_manylinux and not sys.platform.startswith("linux"):
        raise ValueError("`--auto-manylinux` / `--plat-name manylinux` is only supported on Linux")

    if build_ffi:
        cmd = ["cargo", "build", "-p", "empqp-ffi"]
        if profile == "release":
            cmd.append("--release")
        subprocess.run(cmd, cwd=str(repo_root), check=True)
        if include_cuda:
            cuda_cmd = ["cargo", "build", "-p", "empqp-cuda", "--features", "cuda"]
            if profile == "release":
                cuda_cmd.append("--release")
            cuda_env = os.environ.copy()
            cuda_env.setdefault("EMPQP_CUDA_STATIC_CUDART", "1")
            subprocess.run(cuda_cmd, cwd=str(repo_root), env=cuda_env, check=True)

    staged_files: list[Path] = []
    created_libs_dir = not libs_dir.exists()
    libs_dir.mkdir(parents=True, exist_ok=True)

    try:
        ffi_src = find_built_lib(repo_root, profile, "empqp_ffi")
        native_srcs: list[Path] = [ffi_src]

        cuda_src: Path | None = None
        cuda_member: str | None = None
        if include_cuda:
            cuda_src = find_built_lib(repo_root, profile, "empqp_cuda")
            _verify_cuda_binary_not_stub(cuda_src)
            native_srcs.append(cuda_src)

        if sys.platform.startswith("linux"):
            need_readelf = auto_manylinux or check_manylinux or (
                explicit_plat is not None and parse_manylinux_tag(explicit_plat) is not None
            )
            has_readelf = shutil.which("readelf") is not None
            if need_readelf or has_readelf:
                elf_reports = [inspect_elf_binary(p) for p in native_srcs]
                inferred_tag, max_glibc = infer_manylinux_tag(elf_reports)
                if auto_manylinux:
                    plat_tag = inferred_tag
                elif explicit_plat is not None:
                    plat_tag = normalize_plat_tag(explicit_plat)
                else:
                    plat_tag = default_plat_tag()
                validate_elf_reports(
                    elf_reports,
                    plat_tag=plat_tag,
                    strict_manylinux=(check_manylinux or auto_manylinux),
                )
                print(_format_elf_audit_summary(elf_reports, inferred_tag, max_glibc, plat_tag))
            else:
                plat_tag = normalize_plat_tag(explicit_plat) if explicit_plat else default_plat_tag()
        else:
            if check_manylinux:
                print(
                    f"Note: `--check-manylinux` ELF audit only applies on Linux (current platform: {sys.platform}).",
                    file=sys.stderr,
                )
            plat_tag = normalize_plat_tag(explicit_plat) if explicit_plat else default_plat_tag()

        ffi_dst = libs_dir / ffi_src.name
        shutil.copy2(ffi_src, ffi_dst)
        _maybe_strip_shared_lib(ffi_dst)
        staged_files.append(ffi_dst)

        if cuda_src is not None:
            cuda_dst = libs_dir / cuda_src.name
            shutil.copy2(cuda_src, cuda_dst)
            _maybe_strip_shared_lib(cuda_dst)
            _verify_cuda_binary_not_stub(cuda_dst)
            staged_files.append(cuda_dst)
            cuda_member = f"empqp/_libs/{cuda_src.name}"

        hdr_src = repo_root / "crates" / "empqp-ffi" / "include" / "empqp.h"
        if hdr_src.is_file():
            hdr_dst = pkg_dir / "empqp.h"
            shutil.copy2(hdr_src, hdr_dst)
            staged_files.append(hdr_dst)

        _clean_setuptools_artifacts(py_root)
        before = set(dist_dir.glob("*.whl"))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                str(dist_dir),
                str(py_root),
            ],
            cwd=str(py_root),
            check=True,
        )
        after = set(dist_dir.glob("*.whl"))
        new_wheels = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
        if not new_wheels:
            existing = sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)
            if not existing:
                raise RuntimeError(f"No wheel produced in {dist_dir}")
            whl_path = existing[0]
        else:
            whl_path = new_wheels[0]

        license_entries = _load_license_entries(repo_root, py_root)

        whl_path = _retag_platform_wheel(whl_path, plat_tag, license_entries)

        expected_member = f"empqp/_libs/{ffi_src.name}"
        expected_tag = f"py3-none-{plat_tag}"
        if not whl_path.name.endswith(f"-{expected_tag}.whl"):
            raise RuntimeError(
                f"Built wheel {whl_path.name} does not carry expected platform tag {expected_tag}"
            )
        with zipfile.ZipFile(whl_path, "r") as zf:
            names = set(zf.namelist())
            if expected_member not in names:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} is missing staged native library {expected_member}"
                )
            if cuda_member is not None and cuda_member not in names:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} is missing staged CUDA library {cuda_member}"
                )
            leaked_cudart = sorted(n for n in names if _FORBIDDEN_CUDART_RE.search(n))
            if leaked_cudart:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} unexpectedly bundles forbidden CUDA runtime "
                    f"library(s): {', '.join(leaked_cudart)}"
                )
            if not include_cuda:
                leaked_cuda = sorted(
                    n for n in names if n.startswith("empqp/_libs/") and "empqp_cuda" in n
                )
                if leaked_cuda:
                    raise RuntimeError(
                        f"CPU wheel {whl_path.name} unexpectedly contains stale CUDA library: "
                        f"{', '.join(leaked_cuda)}"
                    )
            wheel_meta = [n for n in names if n.endswith(".dist-info/WHEEL")]
            if not wheel_meta:
                raise RuntimeError(f"Built wheel {whl_path.name} is missing .dist-info/WHEEL")
            dist_info_dir = wheel_meta[0].rsplit("/", 1)[0]
            meta_txt = zf.read(wheel_meta[0]).decode("utf-8")
            if "Root-Is-Purelib: false" not in meta_txt or f"Tag: {expected_tag}" not in meta_txt:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} WHEEL metadata mismatch:\n{meta_txt}"
                )
            pkg_meta_txt = zf.read(f"{dist_info_dir}/METADATA").decode("utf-8")
            pkg_meta_headers = pkg_meta_txt.split("\n\n", 1)[0].splitlines()
            meta_ver_lines = [
                ln.split(":", 1)[1].strip()
                for ln in pkg_meta_headers
                if ln.startswith("Metadata-Version:")
            ]
            meta_ver_ok = False
            for mv in meta_ver_lines:
                try:
                    if tuple(int(x) for x in mv.split(".")) >= (2, 4):
                        meta_ver_ok = True
                        break
                except ValueError:
                    pass
            if not meta_ver_ok:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} METADATA must declare Metadata-Version >= 2.4 "
                    f"(found: {meta_ver_lines!r})"
                )
            expected_lic_expr = f"License-Expression: {EXPECTED_LICENSE_EXPRESSION}"
            if expected_lic_expr not in pkg_meta_headers:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} METADATA missing `{expected_lic_expr}`"
                )
            for lic_name, lic_bytes in license_entries:
                lic_member = f"{dist_info_dir}/licenses/{lic_name}"
                if lic_member not in names or zf.read(lic_member) != lic_bytes:
                    raise RuntimeError(
                        f"Built wheel {whl_path.name} is missing or mismatched license {lic_member}"
                    )
                if f"License-File: {lic_name}" not in pkg_meta_headers:
                    raise RuntimeError(
                        f"Built wheel {whl_path.name} METADATA missing License-File: {lic_name}"
                    )
            record_member = f"{dist_info_dir}/RECORD"
            rec_rows = list(csv.reader(io.StringIO(zf.read(record_member).decode("utf-8"))))
            rec_map = {row[0]: (row[1], row[2]) for row in rec_rows if row}
            if set(rec_map.keys()) != names:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} RECORD entries do not match archive members"
                )
            if rec_map[record_member] != ("", ""):
                raise RuntimeError(
                    f"Built wheel {whl_path.name} RECORD self-entry must have empty hash and size"
                )
            for member in names:
                if member == record_member:
                    continue
                raw = zf.read(member)
                expected_hash = (
                    "sha256="
                    + base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
                    .rstrip(b"=")
                    .decode("ascii")
                )
                if rec_map[member] != (expected_hash, str(len(raw))):
                    raise RuntimeError(
                        f"Built wheel {whl_path.name} RECORD hash/size mismatch for {member}"
                    )

        if run_auditwheel:
            if sys.platform.startswith("linux"):
                run_auditwheel_show(
                    whl_path,
                    strict_tag=(plat_tag if (check_manylinux or parse_manylinux_tag(plat_tag)) else None),
                )
            else:
                print(
                    f"Note: `--auditwheel` only applies on Linux (current platform: {sys.platform}).",
                    file=sys.stderr,
                )

        return whl_path
    finally:
        _clean_setuptools_artifacts(py_root)
        if not keep_staged:
            for p in staged_files:
                if p.exists():
                    p.unlink()
            if created_libs_dir and libs_dir.exists():
                try:
                    libs_dir.rmdir()
                except OSError:
                    pass


def main(argv: list[str] | None = None) -> int:
    default_repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Build platform wheel for empqp Python bindings.")
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--profile", choices=("release", "debug"), default="release")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-build", action="store_true", help="Reuse pre-built Cargo artifacts.")
    parser.add_argument(
        "--include-cuda",
        action="store_true",
        help=(
            "Bundle libempqp_cuda / empqp_cuda.dll into a single wheel for offline or private distribution "
            "(PyPI releases use `--build-cuda-package` for the split `empqp` + `empqp-cuda` packages)."
        ),
    )
    parser.add_argument(
        "--build-cuda-package",
        action="store_true",
        help=(
            "Also build the companion `empqp-cuda` wheel (bindings/python-cuda) into the same output directory."
        ),
    )
    parser.add_argument(
        "--keep-staged",
        action="store_true",
        help="Keep staged shared libraries in empqp/_libs/ after wheel creation.",
    )
    parser.add_argument(
        "--plat-name",
        type=str,
        default=None,
        help=(
            "Override PEP 425 wheel platform tag (e.g. win_amd64, manylinux_2_28_x86_64), "
            "or pass `manylinux` / `auto-manylinux` on Linux to infer from ELF GLIBC versions."
        ),
    )
    parser.add_argument(
        "--auto-manylinux",
        action="store_true",
        help=(
            "On Linux, automatically infer and apply the minimum compliant PEP 600 "
            "`manylinux_2_X_<arch>` tag from the ELF binaries' max `GLIBC_*` symbol version."
        ),
    )
    parser.add_argument(
        "--check-manylinux",
        action="store_true",
        help=(
            "On Linux, strictly audit ELF binaries via `readelf` (GLIBC floor, allowed "
            "DT_NEEDED libraries, zero RPATH/RUNPATH, zero libcudart.so)."
        ),
    )
    parser.add_argument(
        "--auditwheel",
        action="store_true",
        help="If `auditwheel` is installed on Linux, run `auditwheel show` to verify compliance.",
    )
    args = parser.parse_args(argv)

    whl = build_wheel(
        repo_root=args.repo_root.resolve(),
        profile=args.profile,
        out_dir=args.out_dir.resolve() if args.out_dir else None,
        build_ffi=not args.no_build,
        include_cuda=args.include_cuda,
        keep_staged=args.keep_staged,
        plat_name=args.plat_name,
        auto_manylinux=args.auto_manylinux,
        check_manylinux=args.check_manylinux,
        run_auditwheel=args.auditwheel,
    )
    print(f"Built wheel: {whl} ({os.path.getsize(whl)} bytes)")

    if args.build_cuda_package:
        cuda_script = args.repo_root.resolve() / "bindings" / "python-cuda" / "scripts" / "build_cuda_wheel.py"
        spec = importlib.util.spec_from_file_location("empqp_build_cuda_wheel", cuda_script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load companion CUDA wheel builder at {cuda_script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cuda_whl = mod.build_cuda_wheel(
            repo_root=args.repo_root.resolve(),
            profile=args.profile,
            out_dir=args.out_dir.resolve() if args.out_dir else None,
            build_cuda=not args.no_build,
            keep_staged=args.keep_staged,
            plat_name=args.plat_name,
            auto_manylinux=args.auto_manylinux,
            check_manylinux=args.check_manylinux,
            run_auditwheel=args.auditwheel,
        )
        print(f"Built companion CUDA wheel: {cuda_whl} ({os.path.getsize(cuda_whl)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
