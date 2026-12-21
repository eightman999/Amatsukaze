use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rustc-check-cfg=cfg(mio_local_writer)");
    if env::var_os("CARGO_FEATURE_MAC_NATIVE").is_none()
        || env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR")).join("mio-models");
    let status = Command::new("/usr/bin/clang++")
        .args([
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fobjc-arc",
            "-DACCELERATE_NEW_LAPACK",
            "-framework",
            "CoreML",
            "-framework",
            "Foundation",
            "-framework",
            "Accelerate",
            "native/models.mm",
            "-o",
        ])
        .arg(out)
        .status()
        .expect("Xcode Command Line Tools are required");
    assert!(status.success(), "Failed to build the native model worker");
    // Optional; only use the installed C API, never fetch a runtime or GGUF.
    if [
        "llama.cpp/include/llama.h",
        "ggml/include/ggml.h",
        "json-c/include/json-c/json.h",
    ]
    .iter()
    .all(|p| std::path::Path::new("/opt/homebrew/opt").join(p).is_file())
    {
        let writer =
            PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR")).join("mio-writer");
        let output = Command::new("/usr/bin/clang++")
            .args([
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-isystem",
                "/opt/homebrew/opt/llama.cpp/include",
                "-isystem",
                "/opt/homebrew/opt/ggml/include",
                "-isystem",
                "/opt/homebrew/opt/json-c/include",
                "native/writer.cpp",
                "-L/opt/homebrew/opt/llama.cpp/lib",
                "-L/opt/homebrew/opt/ggml/lib",
                "-L/opt/homebrew/opt/json-c/lib",
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-ljson-c",
                "-o",
            ])
            .arg(writer)
            .output()
            .expect("native writer build");
        if output.status.success() {
            println!("cargo:rustc-cfg=mio_local_writer");
        } else {
            println!(
                "cargo:warning=Optional local writer disabled. {}",
                String::from_utf8_lossy(&output.stderr)
                    .lines()
                    .next()
                    .unwrap_or("C++ API mismatch")
            );
        }
    }
}
