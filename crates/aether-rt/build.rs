use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let metal_src = repo_root.join("metal");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("metal_build");

    // Re-run whenever Metal kernels or runtime change
    println!("cargo:rerun-if-changed={}", metal_src.join("CMakeLists.txt").display());
    println!("cargo:rerun-if-changed={}", metal_src.join("kernels").display());
    println!("cargo:rerun-if-changed={}", metal_src.join("runtime/aether_metal_rt.h").display());
    println!("cargo:rerun-if-changed={}", metal_src.join("runtime/aether_metal_rt.mm").display());
    if let Ok(entries) = std::fs::read_dir(metal_src.join("kernels")) {
        for e in entries.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }

    let status = Command::new("cmake")
        .args([
            "-G", "Ninja",
            "-S", metal_src.to_str().unwrap(),
            "-B", build_dir.to_str().unwrap(),
            "-DCMAKE_BUILD_TYPE=Release",
        ])
        .status()
        .expect("failed to invoke cmake");
    assert!(status.success(), "cmake configure failed");

    let status = Command::new("cmake")
        .args(["--build", build_dir.to_str().unwrap()])
        .status()
        .expect("failed to build metal_rt");
    assert!(status.success(), "cmake build failed");

    let metallib = build_dir.join("aether_kernels.metallib");
    println!("cargo:rustc-env=AETHER_METALLIB_PATH={}", metallib.display());
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=static=aether_metal_rt");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
}
