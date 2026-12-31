//! Builds the vendored x265 (8-bit) with its assembly when nasm is available,
//! plus the C shim the bindings call.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-env-changed=NASM");
    // docs.rs only documents; it has no MSVC to build the C code with.
    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch != "x86_64" {
        panic!("x265 builds for x86_64 only, not {arch}");
    }
    let nasm = std::env::var("NASM").unwrap_or_else(|_| "nasm".into());
    let nasm = Command::new(&nasm).arg("-v").output().is_ok_and(|o| o.status.success()).then_some(nasm);
    if nasm.is_none() {
        println!("cargo:warning=nasm not found: x265 builds without assembly and runs several times slower");
    }
    build_x265(nasm.as_deref());
}

/// x265 is C++ with a CMake build; always built optimized, since a debug x265
/// can't keep up with real time.
fn build_x265(nasm: Option<&str>) {
    let src = Path::new("vendor/x265/source");
    if !src.join("CMakeLists.txt").exists() {
        panic!("vendor/x265 is empty: run `git submodule update --init`");
    }
    let mut config = cmake_config(src);
    config
        .define("ENABLE_SHARED", "OFF")
        .define("ENABLE_CLI", "OFF")
        .define("ENABLE_ASSEMBLY", if nasm.is_some() { "ON" } else { "OFF" })
        // Its minimum version predates what CMake 4 still accepts.
        .define("CMAKE_POLICY_VERSION_MINIMUM", "3.5");
    if let Some(nasm) = nasm.and_then(full_path) {
        config.define("NASM_EXECUTABLE", nasm);
        if let Some(flags) = visual_studio_nasm_flags(src) {
            config.define("NASM_FLAGS", flags);
        }
    }
    let dst = config.build();
    println!("cargo:rustc-link-search=native={}", dst.join("lib").display());
    let name = if dst.join("lib/x265-static.lib").exists() { "x265-static" } else { "x265" };
    println!("cargo:rustc-link-lib=static={name}");
    match std::env::var("CARGO_CFG_TARGET_OS").unwrap().as_str() {
        // It reads the CPU frequency from the registry.
        "windows" => println!("cargo:rustc-link-lib=advapi32"),
        // MSVC links the C++ runtime by itself; the others need it named.
        "macos" => println!("cargo:rustc-link-lib=c++"),
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }
    cc::Build::new()
        .include(dst.join("include"))
        .file("src/shim.c")
        .opt_level(2)
        .warnings(false)
        .compile("x265_shim");
}

/// The NASM flags x265's Visual Studio build rules use. x265 sets them from its
/// NASM language module, which CMake 4.5 and later no longer load into the
/// scope those rules read, so they would run NASM bare. As a cache entry this
/// only fills in when the module's own value is missing.
fn visual_studio_nasm_flags(src: &Path) -> Option<String> {
    if std::env::var("CARGO_CFG_TARGET_ENV").ok()? != "msvc" {
        return None;
    }
    let x86 = std::env::current_dir().ok()?.join(src).join("common/x86/");
    let x86 = x86.to_str()?.replace('\\', "/");
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").ok()?.as_str() {
        "x86_64" => "-f;win64;-DARCH_X86_64=1",
        "x86" => "-f;win32;-DPREFIX;-DARCH_X86_64=0",
        _ => return None,
    };
    Some(format!(
        "{arch};-DENABLE_CET=0;-I;{x86};-DHAVE_ALIGNED_STACK=0;-DHIGH_BIT_DEPTH=0;-DBIT_DEPTH=8;-DX265_NS=x265"
    ))
}

/// Whether Rust links the C runtime statically (`+crt-static`).
fn static_crt() -> bool {
    std::env::var("CARGO_CFG_TARGET_FEATURE").is_ok_and(|f| f.split(',').any(|f| f == "crt-static"))
}

/// A release CMake build on the same C runtime as the Rust code: the static one
/// with `+crt-static`, else the DLL.
fn cmake_config(src: &Path) -> cmake::Config {
    let static_crt = static_crt();
    let mut config = cmake::Config::new(src);
    config
        .profile("Release")
        .static_crt(static_crt)
        .define("CMAKE_POLICY_DEFAULT_CMP0091", "NEW")
        .define("CMAKE_MSVC_RUNTIME_LIBRARY", if static_crt { "MultiThreaded" } else { "MultiThreadedDLL" });
    config
}

/// CMake wants a tool's full path, not a name on PATH.
fn full_path(tool: &str) -> Option<PathBuf> {
    if Path::new(tool).is_file() {
        return Some(PathBuf::from(tool));
    }
    let output = Command::new("where").arg(tool).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().map(str::trim).find(|line| line.ends_with(".exe")).map(PathBuf::from)
}
