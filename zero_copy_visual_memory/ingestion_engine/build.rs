//! Zero-Copy Visual Memory Engine - Ingestion Engine Build Script
//! 
//! This build script:
//! 1. Compiles the C++/CUDA feature extraction library via CMake
//! 2. Generates Rust FFI bindings using bindgen
//! 3. Links the resulting library for use in the Rust application

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../proto/memory_engine.proto");
    println!("cargo:rerun-if-changed=../compute_kernels/src/feature_extractor.cu");
    println!("cargo:rerun-if-changed=../compute_kernels/src/bindings.cpp");
    println!("cargo:rerun-if-changed=../compute_kernels/include/feature_extractor.cuh");
    println!("cargo:rerun-if-changed=../compute_kernels/CMakeLists.txt");

    // Determine paths
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let compute_kernels_dir = PathBuf::from(&manifest_dir)
        .parent()
        .unwrap()
        .join("compute_kernels");
    
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("compute_kernels_build");

    // Create build directory
    std::fs::create_dir_all(&build_dir).expect("Failed to create build directory");

    // Configure CMake build type based on Cargo profile
    let build_type = if cfg!(debug_assertions) {
        "Debug"
    } else {
        "Release"
    };

    println!("cargo:warning=Building compute kernels in {} mode", build_type);

    // Run CMake configuration
    let cmake_config = Command::new("cmake")
        .arg(&compute_kernels_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={}", build_type))
        .arg(format!("-DCMAKE_INSTALL_PREFIX={}", out_dir.display()))
        .arg("-DCMAKE_CUDA_ARCHITECTURES=75;80;86")
        .current_dir(&build_dir)
        .status();

    match cmake_config {
        Ok(status) if status.success() => {
            println!("cargo:warning=CMake configuration successful");
        }
        Ok(status) => {
            panic!("CMake configuration failed with exit code: {}", status);
        }
        Err(e) => {
            println!("cargo:warning=CMake not found or failed: {}. Using pre-built library if available.", e);
            // Continue without CMake - assume library is pre-built
        }
    }

    // Run CMake build
    let cmake_build = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg(build_type)
        .arg("--target")
        .arg("install")
        .current_dir(&build_dir)
        .status();

    match cmake_build {
        Ok(status) if status.success() => {
            println!("cargo:warning=CMake build successful");
        }
        Ok(status) => {
            println!("cargo:warning=CMake build failed with exit code: {}. Continuing with system library search.", status);
        }
        Err(e) => {
            println!("cargo:warning=CMake build failed: {}. Continuing with system library search.", e);
        }
    }

    // Search for the library in multiple locations
    let lib_search_paths = vec![
        out_dir.join("lib"),
        build_dir.join("lib"),
        compute_kernels_dir.join("build").join("lib"),
        PathBuf::from("/usr/local/lib"),
        PathBuf::from("/usr/lib"),
    ];

    let mut found_lib = false;
    for lib_path in &lib_search_paths {
        if lib_path.exists() {
            println!("cargo:rustc-link-search=native={}", lib_path.display());
            found_lib = true;
        }
    }

    if !found_lib {
        println!("cargo:warning=Feature extractor library not found. Ensure compute_kernels is built.");
    }

    // Link the feature extractor library
    // The library is named "feature_extractor.so" (Linux) or "feature_extractor.dylib" (macOS)
    // Our CMake sets PREFIX "" so there's no "lib" prefix
    println!("cargo:rustc-link-lib=dylib=feature_extractor");

    // Link CUDA runtime
    // Try to find CUDA installation
    let cuda_paths = vec![
        PathBuf::from("/usr/local/cuda"),
        PathBuf::from("/opt/cuda"),
        PathBuf::from("/usr/lib/cuda"),
    ];

    let mut cuda_found = false;
    for cuda_path in &cuda_paths {
        let lib64_path = cuda_path.join("lib64");
        if lib64_path.exists() {
            println!("cargo:rustc-link-search=native={}", lib64_path.display());
            cuda_found = true;
            break;
        }
    }

    if !cuda_found {
        println!("cargo:warning=CUDA not found in standard locations. Set CUDA_PATH environment variable.");
    }

    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");

    // Generate FFI bindings using bindgen if available
    generate_bindings(&compute_kernels_dir, &out_dir);

    // Generate protobuf and gRPC code from proto file
    generate_protobuf(&manifest_dir, &out_dir);
}

fn generate_protobuf(manifest_dir: &str, out_dir: &Path) {
    let proto_file = PathBuf::from(manifest_dir)
        .parent()
        .unwrap()
        .join("proto")
        .join("memory_engine.proto");

    if !proto_file.exists() {
        println!("cargo:warning=Proto file not found at {:?}", proto_file);
        return;
    }

    println!("cargo:warning=Generating protobuf/gRPC code from {:?}", proto_file);

    tonic_build::configure()
        .file_descriptor_set_path(out_dir.join("memory_engine_descriptor.bin"))
        .build_client(true)
        .build_server(false)
        .out_dir(out_dir)
        .compile(&[&proto_file], &[proto_file.parent().unwrap()])
        .expect("Failed to compile protobuf");

    println!("cargo:warning=Protobuf code generated successfully");
}

fn generate_bindings(compute_kernels_dir: &Path, out_dir: &Path) {
    let header_path = compute_kernels_dir.join("include").join("feature_extractor.cuh");
    
    if !header_path.exists() {
        println!("cargo:warning=Header file not found, skipping bindgen");
        return;
    }

    // Try to use bindgen
    let bindings = match bindgen::Builder::default()
        .header(header_path.to_string_lossy())
        .clang_arg("-xcuda")
        .clang_arg("-I/usr/local/cuda/include")
        .clang_arg("-I/opt/cuda/include")
        .derive_debug(true)
        .derive_default(true)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
    {
        Ok(b) => b,
        Err(e) => {
            println!("cargo:warning=Failed to generate bindings: {}. Using manual bindings.", e);
            return;
        }
    };

    let out_path = out_dir.join("bindings.rs");
    if let Err(e) = bindings.write_to_file(&out_path) {
        println!("cargo:warning=Failed to write bindings: {}", e);
    } else {
        println!("cargo:warning=Generated FFI bindings at {}", out_path.display());
    }
}
