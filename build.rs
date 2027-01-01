//! Builds the vendored libopus and SVT-AV1 when their features are on, plus
//! the small C shims telecine calls.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // docs.rs only documents; it has no MSVC to build the C code with.
    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }
    println!("cargo:rerun-if-changed=src/encode/svt_shim.c");
    println!("cargo:rerun-if-changed=src/encode/nvenc_shim.c");
    println!("cargo:rerun-if-changed=src/nvdec_shim.c");
    println!("cargo:rerun-if-env-changed=NASM");
    // The NVIDIA shims load their drivers through D3D11, on Windows only.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        cc::Build::new()
            .include("vendor/nvenc")
            .file("src/encode/nvenc_shim.c")
            .opt_level(2)
            .warnings(false)
            .compile("nvenc_shim");
        cc::Build::new()
            .include("vendor/nvdec")
            .file("src/nvdec_shim.c")
            .opt_level(2)
            .warnings(false)
            .compile("nvdec_shim");
    }
    if std::env::var("CARGO_FEATURE_OPUS").is_ok() {
        build_opus();
    }
    if std::env::var("CARGO_FEATURE_SVT_AV1").is_err() {
        return;
    }
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    match std::env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "x86_64" => {
            let nasm = std::env::var("NASM").unwrap_or_else(|_| "nasm".into());
            let nasm = Command::new(&nasm).arg("-v").output().is_ok_and(|o| o.status.success()).then_some(nasm);
            if nasm.is_none() {
                println!("cargo:warning=nasm not found: SVT-AV1 builds without assembly and runs several times slower");
            }
            build_svt(Asm::X86(nasm.as_deref()));
        }
        // The Arm code is C intrinsics and .S files for the C compiler: no nasm.
        "aarch64" if !windows => build_svt(Asm::Arm),
        arch => panic!("the svt-av1 feature builds for x86_64, and aarch64 on macOS and Linux; disable it for {arch}"),
    }
}

/// Which SIMD code SVT-AV1 builds with.
enum Asm<'a> {
    /// x86 assembly when nasm is there, else plain C.
    X86(Option<&'a str>),
    /// Neon, with SVE where the compiler has it; CPU features are picked at run time.
    Arm,
}

/// libopus with its CMake build, optimized and with its SIMD paths.
fn build_opus() {
    let src = Path::new("vendor/opus");
    if !src.join("CMakeLists.txt").exists() {
        panic!("vendor/opus is empty: run `git submodule update --init`");
    }
    let dst = cmake_config(src)
        // Opus picks the runtime itself.
        .define("OPUS_STATIC_RUNTIME", if static_crt() { "ON" } else { "OFF" })
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("OPUS_BUILD_SHARED_LIBRARY", "OFF")
        .define("OPUS_BUILD_TESTING", "OFF")
        .define("OPUS_BUILD_PROGRAMS", "OFF")
        .define("OPUS_INSTALL_PKG_CONFIG_MODULE", "OFF")
        .define("OPUS_INSTALL_CMAKE_CONFIG_MODULE", "OFF")
        .build();
    println!("cargo:rustc-link-search=native={}", dst.join("lib").display());
    println!("cargo:rustc-link-lib=static=opus");
}

/// SVT-AV1 is C with a CMake build; always built optimized.
fn build_svt(asm: Asm) {
    let src = Path::new("vendor/svt-av1");
    if !src.join("CMakeLists.txt").exists() {
        panic!("vendor/svt-av1 is empty: run `git submodule update --init`");
    }
    let mut config = cmake_config(src);
    config
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("BUILD_APPS", "OFF")
        .define("BUILD_TESTING", "OFF")
        // GCC's link-time objects are no code to Rust's linker.
        .define("SVT_AV1_LTO", "OFF")
        .define("COMPILE_C_ONLY", if matches!(asm, Asm::X86(None)) { "ON" } else { "OFF" });
    if let Asm::X86(Some(nasm)) = asm
        && let Some(nasm) = full_path(nasm)
    {
        config.define("CMAKE_ASM_NASM_COMPILER", nasm);
    }
    let dst = config.build();
    cc::Build::new()
        .include(dst.join("include"))
        .file("src/encode/svt_shim.c")
        .opt_level(2)
        .warnings(false)
        .compile("svt_shim");
    // After the shim, which needs it: single-pass linkers look back no further.
    println!("cargo:rustc-link-search=native={}", dst.join("lib").display());
    println!("cargo:rustc-link-lib=static=SvtAv1Enc");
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
    let windows = cfg!(windows);
    let output = Command::new(if windows { "where" } else { "which" }).arg(tool).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().map(str::trim).find(|line| !windows || line.ends_with(".exe")).map(PathBuf::from)
}
