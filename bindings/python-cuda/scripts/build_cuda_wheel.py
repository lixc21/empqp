#!/usr/bin/env python3
"""Build a self-contained platform wheel for the companion ``empqp-cuda`` package.

Stages the compiled native ``empqp_cuda`` shared library (built with ``--features cuda``
and ``EMPQP_CUDA_STATIC_CUDART=1``) into ``bindings/python-cuda/empqp_cuda/_libs/``,
audits ELF RPATH / ``libcudart`` / host-FMA / GLIBC constraints on Linux, verifies that
CUDA kernels are embedded (rejecting CPU stubs), packages a ``py3-none-<plat>`` wheel,
and cleans up staged binaries unless ``--keep-staged`` is passed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


CUDA_LICENSE_FILENAMES: tuple[str, ...] = ("LICENSE", "THIRD_PARTY_NOTICES.md")
CUDA_EXPECTED_LICENSE_EXPRESSION = "LicenseRef-MITNC-1.0 AND LicenseRef-NVIDIA-CUDA-EULA"


def _load_shared_wheel_helpers(repo_root: Path):
    helper_path = repo_root / "bindings" / "python" / "scripts" / "build_wheel.py"
    spec = importlib.util.spec_from_file_location("_empqp_wheel_helpers", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared wheel helpers from {helper_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def _audit_linux_zero_host_fma(lib_path: Path) -> None:
    nm_exe = shutil.which("nm")
    if not nm_exe:
        return
    proc = subprocess.run(
        [nm_exe, "-D", "-u", str(lib_path)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    bad: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[-1].split("@", 1)[0]
        if sym in ("fma", "fmaf", "fmal"):
            bad.append(sym)
    if bad:
        raise RuntimeError(
            f"Refusing to bundle {lib_path}: forbidden host-side ELF FMA imports detected: {bad}"
        )


def build_cuda_wheel(
    *,
    repo_root: Path,
    profile: str = "release",
    out_dir: Path | None = None,
    build_cuda: bool = True,
    keep_staged: bool = False,
    plat_name: str | None = None,
    auto_manylinux: bool = False,
    check_manylinux: bool = False,
    run_auditwheel: bool = False,
) -> Path:
    bw = _load_shared_wheel_helpers(repo_root)
    cuda_py_root = repo_root / "bindings" / "python-cuda"
    pkg_dir = cuda_py_root / "empqp_cuda"
    libs_dir = pkg_dir / "_libs"
    dist_dir = out_dir if out_dir is not None else (cuda_py_root / "dist")
    dist_dir.mkdir(parents=True, exist_ok=True)

    bw._check_setuptools_pep639()

    explicit_plat = plat_name.strip() if plat_name is not None else None
    if explicit_plat is not None and explicit_plat.lower() in (
        "manylinux",
        "auto-manylinux",
        "auto_manylinux",
    ):
        auto_manylinux = True
        explicit_plat = None

    if auto_manylinux and explicit_plat is not None:
        raise ValueError("Cannot combine `--auto-manylinux` with an explicit `--plat-name`")
    if auto_manylinux and not sys.platform.startswith("linux"):
        raise ValueError("`--auto-manylinux` / `--plat-name manylinux` is only supported on Linux")

    if build_cuda:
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
        cuda_src = bw.find_built_lib(repo_root, profile, "empqp_cuda")
        bw._verify_cuda_binary_not_stub(cuda_src)

        if sys.platform.startswith("linux"):
            _audit_linux_zero_host_fma(cuda_src)
            need_readelf = auto_manylinux or check_manylinux or (
                explicit_plat is not None and bw.parse_manylinux_tag(explicit_plat) is not None
            )
            has_readelf = shutil.which("readelf") is not None
            if need_readelf or has_readelf:
                elf_reports = [bw.inspect_elf_binary(cuda_src)]
                inferred_tag, max_glibc = bw.infer_manylinux_tag(elf_reports)
                if auto_manylinux:
                    plat_tag = inferred_tag
                elif explicit_plat is not None:
                    plat_tag = bw.normalize_plat_tag(explicit_plat)
                else:
                    plat_tag = bw.default_plat_tag()
                bw.validate_elf_reports(
                    elf_reports,
                    plat_tag=plat_tag,
                    strict_manylinux=(check_manylinux or auto_manylinux),
                )
                print(bw._format_elf_audit_summary(elf_reports, inferred_tag, max_glibc, plat_tag))
            else:
                plat_tag = (
                    bw.normalize_plat_tag(explicit_plat)
                    if explicit_plat
                    else bw.default_plat_tag()
                )
        else:
            if check_manylinux:
                print(
                    f"Note: `--check-manylinux` ELF audit only applies on Linux (current platform: {sys.platform}).",
                    file=sys.stderr,
                )
            plat_tag = (
                bw.normalize_plat_tag(explicit_plat) if explicit_plat else bw.default_plat_tag()
            )

        cuda_dst = libs_dir / cuda_src.name
        shutil.copy2(cuda_src, cuda_dst)
        bw._maybe_strip_shared_lib(cuda_dst)
        bw._verify_cuda_binary_not_stub(cuda_dst)
        staged_files.append(cuda_dst)

        bw._clean_setuptools_artifacts(cuda_py_root)
        before = set(dist_dir.glob("empqp_cuda-*.whl"))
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
                str(cuda_py_root),
            ],
            cwd=str(cuda_py_root),
            check=True,
        )
        after = set(dist_dir.glob("empqp_cuda-*.whl"))
        new_wheels = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
        if not new_wheels:
            existing = sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)
            if not existing:
                raise RuntimeError(f"No empqp-cuda wheel produced in {dist_dir}")
            whl_path = existing[0]
        else:
            whl_path = new_wheels[0]

        license_entries: list[tuple[str, bytes]] = []
        for lic_name in CUDA_LICENSE_FILENAMES:
            pkg_lic = cuda_py_root / lic_name
            if not pkg_lic.is_file():
                raise FileNotFoundError(f"Required empqp-cuda license/notice file missing: {pkg_lic}")
            pkg_bytes = pkg_lic.read_bytes()
            if lic_name == "LICENSE":
                repo_lic = repo_root / lic_name
                if repo_lic.is_file() and repo_lic.read_bytes() != pkg_bytes:
                    raise RuntimeError(
                        f"License mismatch between {pkg_lic} and {repo_lic}; keep them byte-identical."
                    )
            license_entries.append((lic_name, pkg_bytes))

        whl_path = bw._retag_platform_wheel(whl_path, plat_tag, license_entries)

        expected_member = f"empqp_cuda/_libs/{cuda_src.name}"
        expected_tag = f"py3-none-{plat_tag}"
        if not whl_path.name.endswith(f"-{expected_tag}.whl"):
            raise RuntimeError(
                f"Built wheel {whl_path.name} does not carry expected platform tag {expected_tag}"
            )

        with zipfile.ZipFile(whl_path, "r") as zf:
            names = set(zf.namelist())
            if expected_member not in names:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} is missing staged CUDA library {expected_member}"
                )
            leaked_cudart = sorted(n for n in names if bw._FORBIDDEN_CUDART_RE.search(n))
            if leaked_cudart:
                raise RuntimeError(
                    f"Built wheel {whl_path.name} unexpectedly bundles forbidden CUDA runtime "
                    f"library(s): {', '.join(leaked_cudart)}"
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
            expected_lic_expr = f"License-Expression: {CUDA_EXPECTED_LICENSE_EXPRESSION}"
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
                bw.run_auditwheel_show(
                    whl_path,
                    strict_tag=(
                        plat_tag
                        if (check_manylinux or bw.parse_manylinux_tag(plat_tag))
                        else None
                    ),
                )
            else:
                print(
                    f"Note: `--auditwheel` only applies on Linux (current platform: {sys.platform}).",
                    file=sys.stderr,
                )

        return whl_path
    finally:
        bw._clean_setuptools_artifacts(cuda_py_root)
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
    parser = argparse.ArgumentParser(
        description="Build platform wheel for the companion empqp-cuda package."
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--profile", choices=("release", "debug"), default="release")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-build", action="store_true", help="Reuse pre-built Cargo artifacts.")
    parser.add_argument(
        "--keep-staged",
        action="store_true",
        help="Keep staged CUDA shared library in empqp_cuda/_libs/ after wheel creation.",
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
        help="On Linux, infer minimum PEP 600 manylinux tag from ELF GLIBC symbols.",
    )
    parser.add_argument(
        "--check-manylinux",
        action="store_true",
        help="On Linux, strictly audit ELF binary via readelf (GLIBC, DT_NEEDED, 0 RPATH, 0 libcudart).",
    )
    parser.add_argument(
        "--auditwheel",
        action="store_true",
        help="If auditwheel is installed on Linux, run `auditwheel show`.",
    )
    args = parser.parse_args(argv)

    whl = build_cuda_wheel(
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
    print(f"Built CUDA wheel: {whl} ({os.path.getsize(whl)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
