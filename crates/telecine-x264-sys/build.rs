//! Builds the vendored x264 (8-bit, 4:2:0) with its assembly when nasm is
//! available, plus the C shim the bindings call.

use std::path::{Path, PathBuf};
use std::process::Command;

const SRCS: &[&str] = &[
    "common/osdep.c",
    "common/base.c",
    "common/cpu.c",
    "common/tables.c",
    "encoder/api.c",
];

const SRCS_X: &[&str] = &[
    "common/mc.c",
    "common/predict.c",
    "common/pixel.c",
    "common/macroblock.c",
    "common/frame.c",
    "common/dct.c",
    "common/cabac.c",
    "common/common.c",
    "common/rectangle.c",
    "common/set.c",
    "common/quant.c",
    "common/deblock.c",
    "common/vlc.c",
    "common/mvpred.c",
    "common/bitstream.c",
    "common/threadpool.c",
    "encoder/analyse.c",
    "encoder/me.c",
    "encoder/ratecontrol.c",
    "encoder/set.c",
    "encoder/macroblock.c",
    "encoder/cabac.c",
    "encoder/cavlc.c",
    "encoder/encoder.c",
    "encoder/lookahead.c",
];

const SRCS_X86: &[&str] = &["common/x86/mc-c.c", "common/x86/predict-c.c"];

const ASM_X: &[&str] = &[
    "common/x86/dct-64.asm",
    "common/x86/trellis-64.asm",
    "common/x86/bitstream-a.asm",
    "common/x86/const-a.asm",
    "common/x86/cabac-a.asm",
    "common/x86/dct-a.asm",
    "common/x86/deblock-a.asm",
    "common/x86/mc-a.asm",
    "common/x86/mc-a2.asm",
    "common/x86/pixel-a.asm",
    "common/x86/predict-a.asm",
    "common/x86/quant-a.asm",
    "common/x86/sad-a.asm",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-env-changed=NASM");
    // docs.rs only documents; it has no compiler to build the C code with.
    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if arch != "x86_64" {
        panic!("x264 builds for x86_64 only, not {arch}");
    }
    let nasm = std::env::var("NASM").unwrap_or_else(|_| "nasm".into());
    let nasm = Command::new(&nasm).arg("-v").output().is_ok_and(|o| o.status.success()).then_some(nasm);
    if nasm.is_none() {
        println!("cargo:warning=nasm not found: x264 builds without assembly and runs several times slower");
    }
    build_x264(nasm.as_deref());
}

fn build_x264(nasm: Option<&str>) {
    let src = PathBuf::from("vendor/x264");
    if !src.join("x264.h").exists() {
        panic!("vendor/x264 is empty: run `git submodule update --init`");
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("x264");
    std::fs::create_dir_all(&out).unwrap();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let windows = os == "windows";
    write_config(&out, nasm.is_some(), &os);

    let mut objects = Vec::new();
    if let Some(nasm) = nasm {
        objects.push(nasm_object(nasm, &src, &out, "common/x86/cpu-a.asm", false, &os));
        for file in ASM_X {
            objects.push(nasm_object(nasm, &src, &out, file, true, &os));
        }
    }

    let mut base = cc::Build::new();
    base.include(&out)
        .include(&src)
        .define("NDEBUG", None)
        .define("HAVE_STRING_H", None)
        .opt_level(2)
        .warnings(false);
    if base.get_compiler().is_like_msvc() {
        // The C99 headers MSVC lacks; other compilers refuse them.
        base.include(src.join("extras")).flag("-fp:fast").flag("-GS-");
    } else {
        base.flag("-ffast-math").flag("-std=gnu99").define("_GNU_SOURCE", None);
    }

    let paths = |files: &[&str]| files.iter().map(|f| src.join(f)).collect::<Vec<_>>();
    let mut common = base.clone();
    common.files(paths(SRCS));
    if windows {
        common.file(src.join("common/win32thread.c"));
    }
    objects.extend(common.compile_intermediates());
    let mut templated = base.clone();
    templated.define("HIGH_BIT_DEPTH", "0").define("BIT_DEPTH", "8").files(paths(SRCS_X));
    if nasm.is_some() {
        templated.files(paths(SRCS_X86));
    }
    objects.extend(templated.compile_intermediates());
    objects.extend(base.clone().file("src/shim.c").compile_intermediates());

    cc::Build::new().objects(objects).compile("x264");
    if !windows {
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
}

fn write_config(out: &Path, asm: bool, os: &str) {
    let mut config = String::new();
    if asm {
        config.push_str("#define HAVE_MMX 1\n");
    }
    if os == "windows" {
        config.push_str(
            "#define SYS_WINDOWS 1
#define HAVE_WIN32THREAD 1
#define HAVE_POSIXTHREAD 0
#define HAVE_MALLOC_H 0
#define HAVE_STRTOK_R 0
#define HAVE_SYSCONF 0
#define fseek _fseeki64
#define ftell _ftelli64
",
        );
    } else {
        // macOS has no malloc.h.
        let (sys, malloc_h) = if os == "macos" { ("MACOSX", 0) } else { ("LINUX", 1) };
        config.push_str(&format!(
            "#define SYS_{sys} 1
#define HAVE_WIN32THREAD 0
#define HAVE_POSIXTHREAD 1
#define HAVE_MALLOC_H {malloc_h}
#define HAVE_STRTOK_R 1
#define HAVE_SYSCONF 1
"
        ));
    }
    config.push_str(
        "#define ARCH_X86_64 1
#define STACK_ALIGNMENT 16
#define HAVE_THREAD 1
#define HAVE_LOG2F 1
#define HAVE_BITDEPTH8 1
#define CHROMA_FORMAT CHROMA_420
#define HAVE_GPL 1
#define HAVE_INTERLACED 1
#define __SSE__ 1
",
    );
    for name in [
        "ALTIVEC", "ALTIVEC_H", "ARMV6", "ARMV6T2", "NEON", "AARCH64", "BEOSTHREAD",
        "SWSCALE", "LAVF", "FFMS", "GPAC", "AVS", "VECTOREXT", "CPU_COUNT", "OPENCL", "THP", "LSMASH",
        "X86_INLINE_ASM", "AS_FUNC", "INTEL_DISPATCHER", "MSA", "LSX", "MMAP", "WINRT", "VSX", "ARM_INLINE_ASM",
        "CLOCK_GETTIME", "BITDEPTH10", "ELF_AUX_INFO", "GETAUXVAL", "SYNC_FETCH_AND_ADD",
        "DOTPROD", "I8MM", "SVE", "SVE2", "AS_ARCHEXT_DOTPROD_DIRECTIVE", "AS_ARCHEXT_I8MM_DIRECTIVE",
        "AS_ARCHEXT_SVE_DIRECTIVE", "AS_ARCHEXT_SVE2_DIRECTIVE",
    ] {
        config.push_str(&format!("#define HAVE_{name} 0\n"));
    }
    std::fs::write(out.join("config.h"), config).unwrap();
    std::fs::write(
        out.join("x264_config.h"),
        "#define X264_GPL           1
#define X264_INTERLACED    1
#define X264_BIT_DEPTH     8
#define X264_CHROMA_FORMAT X264_CSP_I420
#define X264_VERSION \"\"
#define X264_POINTVER \"0.165.x\"
",
    )
    .unwrap();
}

/// Assembles one file; `templated` ones are built for 8-bit with the `x264_8` prefix.
fn nasm_object(nasm: &str, src: &Path, out: &Path, file: &str, templated: bool, os: &str) -> PathBuf {
    let object = out.join(file.replace(['/', '.'], "_") + ".obj");
    let mut cmd = Command::new(nasm);
    cmd.arg(format!("-I{}/", src.display()))
        .arg(format!("-I{}/", src.join("common/x86").display()))
        .args(["-DARCH_X86_64=1", "-DSTACK_ALIGNMENT=16"]);
    if os == "windows" {
        cmd.args(["-f", "win64"]);
    } else if os == "macos" {
        // Mach-O symbols carry a leading underscore.
        cmd.args(["-f", "macho64", "-DPIC", "-DPREFIX"]);
    } else {
        cmd.args(["-f", "elf64", "-DPIC"]);
    }
    if templated {
        cmd.args(["-DBIT_DEPTH=8", "-Dprivate_prefix=x264_8"]);
    }
    cmd.arg("-o").arg(&object).arg(src.join(file));
    let status = cmd.status().expect("running nasm");
    assert!(status.success(), "nasm failed on {file}");
    object
}
