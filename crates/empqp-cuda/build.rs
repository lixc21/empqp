//! Build script for `empqp-cuda`: locates the NVIDIA CUDA Toolkit (`nvcc`) and compiles
//! `cuda/*.cu` into a static kernel archive when the `cuda` feature is enabled.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/empqp_cuda_api.h");
    println!("cargo:rerun-if-changed=cuda/empqp_cuda_common.cuh");
    println!("cargo:rerun-if-changed=cuda/empqp_eval.cu");
    println!("cargo:rerun-if-changed=cuda/empqp_pareto_slim.cu");
    println!("cargo:rerun-if-env-changed=EMPQP_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=EMPQP_CUDA_STATIC_CUDART");
    println!("cargo:rerun-if-env-changed=EMPQP_NVCC_THREADS");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=VSINSTALLDIR");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_msvc = target_env == "msvc";

    let (nvcc, cuda_root) = find_nvcc_and_root();
    let nvcc_ver = detect_nvcc_version(&nvcc);
    let gencode_args = resolve_gencode_args(nvcc_ver);
    let msvc_ctx = if is_msvc {
        Some(discover_msvc_context())
    } else {
        None
    };

    let cu_sources = [
        (
            "empqp_eval.cu",
            if is_msvc {
                "empqp_eval.obj"
            } else {
                "empqp_eval.o"
            },
        ),
        (
            "empqp_pareto_slim.cu",
            if is_msvc {
                "empqp_pareto_slim.obj"
            } else {
                "empqp_pareto_slim.o"
            },
        ),
    ];
    let lib_path = out_dir.join(if is_msvc {
        "empqp_cuda_kernels.lib"
    } else {
        "libempqp_cuda_kernels.a"
    });

    let mut obj_paths = Vec::with_capacity(cu_sources.len());
    for (src_name, obj_name) in cu_sources {
        let cu_src = manifest_dir.join("cuda").join(src_name);
        let obj_path = out_dir.join(obj_name);
        let mut nvcc_cmd = Command::new(&nvcc);
        nvcc_cmd.arg("-O3").arg("-std=c++17");
        if nvcc_ver.is_some_and(|v| v >= (11, 2)) {
            let nvcc_threads = env::var("EMPQP_NVCC_THREADS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get().min(8))
                        .unwrap_or(4)
                });
            nvcc_cmd.arg("--threads").arg(nvcc_threads.to_string());
        }
        if nvcc_ver.is_some_and(|v| v >= (11, 0)) {
            nvcc_cmd.arg("-Xfatbin=-compress-all");
        }

        for arg in &gencode_args {
            nvcc_cmd.arg(arg);
        }

        if let Some(ref msvc) = msvc_ctx {
            for (k, v) in &msvc.env_overrides {
                nvcc_cmd.env(k, v);
            }
            if let Some(ref cl_dir) = msvc.cl_dir {
                nvcc_cmd.arg("-ccbin").arg(cl_dir);
            }
            let use_static_crt = env::var("CARGO_CFG_TARGET_FEATURE")
                .map(|feats| feats.split(',').any(|tok| tok.trim() == "crt-static"))
                .unwrap_or(false);
            let crt_flag = if use_static_crt { "/MT" } else { "/MD" };
            let need_stl_mismatch = match (nvcc_ver, msvc.cl_ver) {
                (Some(nv), Some(cv)) => nv < (12, 4) && cv >= (19, 40),
                _ => false,
            };
            if need_stl_mismatch {
                nvcc_cmd
                    .arg("-allow-unsupported-compiler")
                    .arg("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
                    .arg("-Xcompiler")
                    .arg(format!(
                        "{crt_flag} /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
                    ));
            } else {
                nvcc_cmd.arg("-Xcompiler").arg(crt_flag);
            }
        } else {
            nvcc_cmd.arg("--compiler-options").arg("-fPIC");
        }

        nvcc_cmd
            .arg("-I")
            .arg(manifest_dir.join("cuda"))
            .arg("-c")
            .arg(&cu_src)
            .arg("-o")
            .arg(&obj_path);

        let status = nvcc_cmd.status().unwrap_or_else(|e| {
            panic!("failed to invoke nvcc ({}): {e}", nvcc.display());
        });
        assert!(
            status.success(),
            "nvcc compilation of {} failed with status {status}",
            cu_src.display()
        );
        obj_paths.push(obj_path);
    }

    if is_msvc {
        let lib_exe = msvc_ctx
            .as_ref()
            .and_then(|m| m.lib_exe.clone())
            .unwrap_or_else(|| PathBuf::from("lib.exe"));
        let mut lib_cmd = Command::new(&lib_exe);
        if let Some(ref msvc) = msvc_ctx {
            for (k, v) in &msvc.env_overrides {
                lib_cmd.env(k, v);
            }
        }
        lib_cmd
            .arg("/NOLOGO")
            .arg(format!("/OUT:{}", lib_path.display()));
        for obj in &obj_paths {
            lib_cmd.arg(obj);
        }
        let lib_status = lib_cmd
            .status()
            .or_else(|_| {
                let mut llvm_cmd = Command::new("llvm-lib");
                llvm_cmd
                    .arg("/NOLOGO")
                    .arg(format!("/OUT:{}", lib_path.display()));
                for obj in &obj_paths {
                    llvm_cmd.arg(obj);
                }
                llvm_cmd.status()
            })
            .expect("failed to invoke lib.exe or llvm-lib to archive empqp_cuda_kernels.lib");
        assert!(
            lib_status.success(),
            "lib archiver failed to create {} with status {lib_status}",
            lib_path.display()
        );
    } else {
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&lib_path);
        for obj in &obj_paths {
            ar_cmd.arg(obj);
        }
        let ar_status = ar_cmd
            .status()
            .expect("failed to invoke ar to archive libempqp_cuda_kernels.a");
        assert!(
            ar_status.success(),
            "ar failed to create {} with status {ar_status}",
            lib_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=empqp_cuda_kernels");

    let mut cuda_lib_dirs = Vec::new();
    if let Some(root) = cuda_root {
        for sub in ["lib64", "lib/x64", "lib"] {
            let cand = root.join(sub);
            if cand.is_dir() {
                println!("cargo:rustc-link-search=native={}", cand.display());
                cuda_lib_dirs.push(cand);
            }
        }
    }

    let use_static_cudart = env::var("EMPQP_CUDA_STATIC_CUDART")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false);

    if use_static_cudart {
        println!("cargo:rustc-link-lib=static=cudart_static");
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=dylib=rt");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
        if target_os == "linux" {
            for dir in &cuda_lib_dirs {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
            }
        }
    }

    if target_os == "linux" {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

fn find_nvcc_and_root() -> (PathBuf, Option<PathBuf>) {
    let exe_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };

    if let Ok(explicit) = env::var("NVCC") {
        let p = PathBuf::from(explicit);
        let root = p.parent().and_then(Path::parent).map(Path::to_path_buf);
        return (p, root);
    }

    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(root_str) = env::var(var) {
            let root = PathBuf::from(root_str);
            let cand = root.join("bin").join(exe_name);
            if cand.is_file() {
                return (cand, Some(root));
            }
        }
    }

    if !cfg!(windows) {
        let std_root = PathBuf::from("/usr/local/cuda");
        let std_nvcc = std_root.join("bin").join(exe_name);
        if std_nvcc.is_file() {
            return (std_nvcc, Some(std_root));
        }
    }

    if let Some(found) = find_in_path(exe_name) {
        let root = found.parent().and_then(Path::parent).map(Path::to_path_buf);
        return (found, root);
    }

    (PathBuf::from(exe_name), None)
}

fn find_in_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn detect_nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let idx = text.find("release ")?;
    let rest = &text[idx + "release ".len()..];
    let ver_str = rest.split([',', ' ', '\r', '\n']).next()?;
    let mut parts = ver_str.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn detect_local_gpu_arches() -> Vec<u32> {
    let out = match Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut set = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let mut parts = trimmed.split('.');
        if let (Some(maj_s), Some(min_s)) = (parts.next(), parts.next()) {
            if let (Ok(maj), Ok(min)) = (maj_s.trim().parse::<u32>(), min_s.trim().parse::<u32>()) {
                if maj >= 5 && min < 10 {
                    set.insert(maj * 10 + min);
                }
            }
        }
    }
    set.into_iter().collect()
}

fn parse_arch_number_and_suffix(raw_ver: &str, orig_tok: &str, kind: &str) -> (u32, String) {
    assert!(
        !raw_ver.is_empty(),
        "invalid EMPQP_CUDA_ARCH {kind} target {orig_tok:?}: missing compute capability digits"
    );
    let (digits, suffix) = match raw_ver.as_bytes().last().copied() {
        Some(b'a') => (&raw_ver[..raw_ver.len() - 1], "a"),
        Some(b'f') => (&raw_ver[..raw_ver.len() - 1], "f"),
        _ => (raw_ver, ""),
    };
    assert!(
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        "invalid EMPQP_CUDA_ARCH {kind} target {orig_tok:?}: expected numeric compute capability (optional trailing 'a'/'f')"
    );
    let num: u32 = digits
        .parse()
        .unwrap_or_else(|_| panic!("invalid EMPQP_CUDA_ARCH {kind} target {orig_tok:?}"));
    assert!(
        num >= 50,
        "invalid EMPQP_CUDA_ARCH {kind} target {orig_tok:?}: expected compute capability >= 50 (e.g. 75, 80, 86, 89, 90)"
    );
    (num, format!("{num}{suffix}"))
}

fn resolve_gencode_args(nvcc_ver: Option<(u32, u32)>) -> Vec<String> {
    let min_supported = match nvcc_ver {
        Some(nv) if nv >= (13, 0) => 75,
        _ => 70,
    };
    let max_supported = match nvcc_ver {
        Some(nv) if nv >= (12, 8) => 120,
        Some(nv) if nv >= (12, 0) => 90,
        Some(nv) if nv >= (11, 8) => 89,
        Some(nv) if nv >= (11, 1) => 86,
        _ => 80,
    };

    if let Ok(raw) = env::var("EMPQP_CUDA_ARCH") {
        let tokens: Vec<String> = raw
            .split([',', ';', ' '])
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if !tokens.is_empty() {
            if tokens.len() == 1 {
                match tokens[0].as_str() {
                    "native" => {
                        let mut local = detect_local_gpu_arches();
                        local.retain(|&a| a >= min_supported && a <= max_supported);
                        if !local.is_empty() {
                            let mut args = Vec::with_capacity(local.len() + 2);
                            for &a in &local {
                                args.push(format!("-gencode=arch=compute_{a},code=sm_{a}"));
                            }
                            if let (Some(&min_a), Some(&max_a)) = (local.first(), local.last()) {
                                args.push(format!(
                                    "-gencode=arch=compute_{min_a},code=compute_{min_a}"
                                ));
                                if max_a != min_a {
                                    args.push(format!(
                                        "-gencode=arch=compute_{max_a},code=compute_{max_a}"
                                    ));
                                }
                            }
                            return args;
                        }
                        if nvcc_ver.is_some_and(|v| v >= (11, 6)) {
                            println!(
                                "cargo:warning=EMPQP_CUDA_ARCH=native: nvidia-smi detected no supported local GPU; delegating to nvcc -arch=native"
                            );
                            return vec!["-arch=native".to_string()];
                        }
                        println!(
                            "cargo:warning=EMPQP_CUDA_ARCH=native: nvidia-smi detected no supported local GPU and nvcc < 11.6 lacks -arch=native; falling back to portable multi-arch build"
                        );
                    }
                    "all" | "all-major" => {
                        return vec![format!("-arch={}", tokens[0])];
                    }
                    _ => {}
                }
            }

            if !(tokens.len() == 1 && tokens[0] == "native") {
                let mut args = Vec::new();
                let mut min_sm: Option<u32> = None;
                let mut max_sm: Option<u32> = None;
                let mut has_ptx = false;
                for t in &tokens {
                    if matches!(t.as_str(), "native" | "all" | "all-major") {
                        panic!(
                            "invalid EMPQP_CUDA_ARCH token {t:?}: standalone shorthand cannot be combined with other architecture targets"
                        );
                    }
                    assert!(
                        t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                        "invalid EMPQP_CUDA_ARCH token {t:?}: only [A-Za-z0-9_]+ (or standalone native/all/all-major) is permitted"
                    );
                    if let Some(ver) = t.strip_prefix("sm_") {
                        let (num, norm) = parse_arch_number_and_suffix(ver, t, "sm");
                        let gencode = format!("-gencode=arch=compute_{norm},code=sm_{norm}");
                        if !args.contains(&gencode) {
                            args.push(gencode);
                        }
                        min_sm = Some(min_sm.map_or(num, |m| m.min(num)));
                        max_sm = Some(max_sm.map_or(num, |m| m.max(num)));
                    } else if let Some(ver) = t.strip_prefix("compute_") {
                        let (_, norm) = parse_arch_number_and_suffix(ver, t, "compute");
                        let gencode = format!("-gencode=arch=compute_{norm},code=compute_{norm}");
                        if !args.contains(&gencode) {
                            args.push(gencode);
                        }
                        has_ptx = true;
                    } else if t.bytes().all(|b| b.is_ascii_digit()) {
                        let (num, norm) = parse_arch_number_and_suffix(t, t, "numeric");
                        let gencode = format!("-gencode=arch=compute_{norm},code=sm_{norm}");
                        if !args.contains(&gencode) {
                            args.push(gencode);
                        }
                        min_sm = Some(min_sm.map_or(num, |m| m.min(num)));
                        max_sm = Some(max_sm.map_or(num, |m| m.max(num)));
                    } else {
                        panic!(
                            "invalid EMPQP_CUDA_ARCH token {t:?}: expected sm_<N>[a|f], compute_<N>[a|f], numeric <N> (>= 50), or standalone native/all/all-major"
                        );
                    }
                }
                if !has_ptx {
                    if let (Some(lo), Some(hi)) = (min_sm, max_sm) {
                        let ptx_lo = format!("-gencode=arch=compute_{lo},code=compute_{lo}");
                        if !args.contains(&ptx_lo) {
                            args.push(ptx_lo);
                        }
                        if hi != lo {
                            let ptx_hi = format!("-gencode=arch=compute_{hi},code=compute_{hi}");
                            if !args.contains(&ptx_hi) {
                                args.push(ptx_hi);
                            }
                        }
                    }
                }
                if !args.is_empty() {
                    return args;
                }
            }
        }
    }

    // Portable multi-arch default covering Turing (sm_75), Ampere (sm_80, sm_86),
    // Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100, sm_120 on nvcc >= 12.8),
    // unioned with any supported local GPU >= sm_75 (never pulling down the fixed
    // compute_75 baseline PTX on legacy Volta hosts).
    // Embed BOTH baseline `compute_75` PTX (eliminates CUDA error 209 on intermediate
    // architectures such as Jetson Orin `sm_87`) AND highest `compute_<max>` PTX
    // (forward-compatible JIT for newer GPUs).
    let mut arches = BTreeSet::new();
    arches.insert(75);
    arches.insert(80);
    if max_supported >= 86 {
        arches.insert(86);
    }
    if max_supported >= 89 {
        arches.insert(89);
    }
    if max_supported >= 90 {
        arches.insert(90);
    }
    if max_supported >= 120 {
        arches.insert(100);
        arches.insert(120);
    }
    for a in detect_local_gpu_arches() {
        if a >= 75 && a <= max_supported {
            arches.insert(a);
        }
    }

    let mut args = Vec::with_capacity(arches.len() + 2);
    for &a in &arches {
        args.push(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    args.push("-gencode=arch=compute_75,code=compute_75".to_string());
    if let Some(&max_a) = arches.iter().next_back() {
        if max_a != 75 {
            args.push(format!(
                "-gencode=arch=compute_{max_a},code=compute_{max_a}"
            ));
        }
    }
    args
}

struct MsvcContext {
    cl_dir: Option<PathBuf>,
    lib_exe: Option<PathBuf>,
    cl_ver: Option<(u32, u32)>,
    env_overrides: BTreeMap<String, String>,
}

fn discover_msvc_context() -> MsvcContext {
    let mut env_overrides = BTreeMap::new();
    let mut cl_exe = find_in_path("cl.exe");
    let mut lib_exe = find_in_path("lib.exe");
    let has_include = env::var_os("INCLUDE").is_some_and(|v| !v.is_empty());

    if cl_exe.is_none() || lib_exe.is_none() || !has_include {
        if let Some(vs_root) = find_vs_install_root() {
            let vcvars64 = vs_root
                .join("VC")
                .join("Auxiliary")
                .join("Build")
                .join("vcvars64.bat");
            if vcvars64.is_file() {
                if let Some(captured) = capture_vcvars_env(&vcvars64) {
                    if let Some(path_val) = captured.get("PATH") {
                        for dir in env::split_paths(path_val) {
                            if cl_exe.is_none() {
                                let cand = dir.join("cl.exe");
                                if cand.is_file() {
                                    cl_exe = Some(cand);
                                }
                            }
                            if lib_exe.is_none() {
                                let cand = dir.join("lib.exe");
                                if cand.is_file() {
                                    lib_exe = Some(cand);
                                }
                            }
                        }
                    }
                    for key in ["PATH", "INCLUDE", "LIB", "LIBPATH", "VCToolsInstallDir"] {
                        if let Some(val) = captured.get(key) {
                            env_overrides.insert(key.to_string(), val.clone());
                        }
                    }
                }
            }

            if cl_exe.is_none() {
                if let Some(host_bin) = find_latest_msvc_host_x64(&vs_root) {
                    let cand_cl = host_bin.join("cl.exe");
                    if cand_cl.is_file() {
                        cl_exe = Some(cand_cl);
                    }
                    let cand_lib = host_bin.join("lib.exe");
                    if cand_lib.is_file() {
                        lib_exe = Some(cand_lib);
                    }
                }
            }
        }
    }

    let cl_dir = cl_exe
        .as_ref()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    if lib_exe.is_none() {
        if let Some(ref dir) = cl_dir {
            let cand = dir.join("lib.exe");
            if cand.is_file() {
                lib_exe = Some(cand);
            }
        }
    }
    let cl_ver = cl_exe
        .as_deref()
        .and_then(|cl| detect_cl_version(cl, &env_overrides));

    MsvcContext {
        cl_dir,
        lib_exe,
        cl_ver,
        env_overrides,
    }
}

fn is_safe_windows_cmd_path(path: &str) -> bool {
    !path.is_empty()
        && !path
            .chars()
            .any(|c| matches!(c, '"' | '%' | '&' | '|' | '<' | '>' | '^' | '\r' | '\n'))
}

fn find_vs_install_root() -> Option<PathBuf> {
    if let Ok(vs) = env::var("VSINSTALLDIR") {
        if is_safe_windows_cmd_path(&vs) {
            let p = PathBuf::from(vs);
            if p.is_dir() {
                return Some(p);
            }
        }
    }

    let mut vswhere_cands = Vec::new();
    for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(base) = env::var(env_key) {
            vswhere_cands.push(
                PathBuf::from(base)
                    .join("Microsoft Visual Studio")
                    .join("Installer")
                    .join("vswhere.exe"),
            );
        }
    }

    for vswhere in vswhere_cands {
        if !vswhere.is_file() {
            continue;
        }
        let out = Command::new(&vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                let s = String::from_utf8_lossy(&o.stdout);
                if let Some(line) = s.lines().map(str::trim).find(|l| !l.is_empty()) {
                    let p = PathBuf::from(line);
                    if p.is_dir() {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

#[cfg(windows)]
fn capture_vcvars_env(vcvars64: &Path) -> Option<BTreeMap<String, String>> {
    use std::os::windows::process::CommandExt;

    let path_str = vcvars64.to_str()?;
    if !is_safe_windows_cmd_path(path_str) {
        return None;
    }
    let raw_cmd = format!("/C \"call \"{path_str}\" >NUL 2>&1 && set\"");
    let out = Command::new("cmd.exe")
        .args(["/D", "/E:ON", "/V:OFF"])
        .raw_arg(&raw_cmd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let key_upper = k.trim().to_ascii_uppercase();
            let norm_key = match key_upper.as_str() {
                "PATH" => "PATH",
                "INCLUDE" => "INCLUDE",
                "LIB" => "LIB",
                "LIBPATH" => "LIBPATH",
                "VCTOOLSINSTALLDIR" => "VCToolsInstallDir",
                _ => continue,
            };
            map.insert(norm_key.to_string(), v.to_string());
        }
    }
    if map.contains_key("PATH") {
        Some(map)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn capture_vcvars_env(_vcvars64: &Path) -> Option<BTreeMap<String, String>> {
    None
}

fn find_latest_msvc_host_x64(vs_root: &Path) -> Option<PathBuf> {
    let msvc_root = vs_root.join("VC").join("Tools").join("MSVC");
    let entries = std::fs::read_dir(&msvc_root).ok()?;
    let mut vers: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    vers.sort();
    for ver_dir in vers.into_iter().rev() {
        let host_x64 = ver_dir.join("bin").join("Hostx64").join("x64");
        if host_x64.join("cl.exe").is_file() {
            return Some(host_x64);
        }
    }
    None
}

fn detect_cl_version(
    cl_exe: &Path,
    env_overrides: &BTreeMap<String, String>,
) -> Option<(u32, u32)> {
    let mut cmd = Command::new(cl_exe);
    for (k, v) in env_overrides {
        cmd.env(k, v);
    }
    if let Ok(out) = cmd.output() {
        for buf in [&out.stderr, &out.stdout] {
            let text = String::from_utf8_lossy(buf);
            if let Some(idx) = text.find("Version ") {
                let rest = &text[idx + "Version ".len()..];
                let token = rest.split_whitespace().next().unwrap_or("");
                let mut parts = token.split('.');
                if let (Some(maj_s), Some(min_s)) = (parts.next(), parts.next()) {
                    if let (Ok(maj), Ok(min)) = (maj_s.parse::<u32>(), min_s.parse::<u32>()) {
                        return Some((maj, min));
                    }
                }
            }
        }
    }
    // Fallback: parse MSVC toolset directory `...\MSVC\14.44.xxxxx\...` -> `(19, 44)`.
    for comp in cl_exe.components() {
        if let Some(s) = comp.as_os_str().to_str() {
            let mut parts = s.split('.');
            if let (Some("14"), Some(min_s)) = (parts.next(), parts.next()) {
                if let Ok(min) = min_s.parse::<u32>() {
                    return Some((19, min));
                }
            }
        }
    }
    None
}
