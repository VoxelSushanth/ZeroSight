cmake_minimum_required(VERSION 3.20)
project(compute_kernels 
    VERSION 1.0.0
    LANGUAGES CXX CUDA
    DESCRIPTION "Zero-Copy Visual Memory Engine - CUDA Feature Extraction Kernels"
)

# =============================================================================
# CMake Configuration & Standards
# =============================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# =============================================================================
# Build Type Configuration
# =============================================================================
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")

# =============================================================================
# CUDA Architecture Detection & Configuration
# =============================================================================
# Auto-detect GPU architecture if not specified
if(NOT CMAKE_CUDA_ARCHITECTURES)
    find_package(CUDAToolkit REQUIRED)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.0")
        # Support common architectures for edge devices and datacenter GPUs
        # 75 = Turing (Jetson Xavier, RTX 20xx), 80 = Ampere (A100, RTX 30xx), 
        # 86 = Ampere (RTX 30xx mobile), 89 = Ada Lovelace (RTX 40xx)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89" CACHE STRING "CUDA architectures" FORCE)
    else()
        set(CMAKE_CUDA_ARCHITECTURES "70;75" CACHE STRING "CUDA architectures" FORCE)
    endif()
endif()

message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# =============================================================================
# Compiler Flags for Maximum GPU Optimization
# =============================================================================

# CUDA NVCC Flags - Performance Critical
set(CUDA_NVCC_FLAGS "")

# --- Optimization Level ---
# -O3: Maximum optimization level for release builds
# --use_fast_math: Use fast math operations (approximate transcendental functions)
#                  Gains: 2-8x speedup on sin/cos/exp/log at cost of ~1 ULP precision
# --ftz=true: Flush denormals to zero (prevents performance-killing denormal handling)
# --prec-div=false: Use approximate division (faster, less precise)
# --prec-sqrt=false: Use approximate square root (faster, less precise)
list(APPEND CUDA_NVCC_FLAGS 
    "-O3"
    "--use_fast_math"
    "--ftz=true"
    "--prec-div=false"
    "--prec-sqrt=false"
    "--default-stream=per-thread"
)

# --- PTX Generation for Forward Compatibility ---
# Generate PTX for the highest architecture to allow forward compatibility
# This allows the binary to run on future GPU architectures via JIT compilation
list(APPEND CUDA_NVCC_FLAGS "--generate-code=arch=compute_89,code=[compute_89,sm_89]")

# --- Kernel Inlining & Specialization ---
# --inline: Aggressive inlining of device functions
list(APPEND CUDA_NVCC_FLAGS "--inline")

# Verbose PTX output only in debug builds for profiling
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    list(APPEND CUDA_NVCC_FLAGS "--ptxas-options=-v")
    list(APPEND CUDA_NVCC_FLAGS "--ptxas-options=--register-usage-level=10")
endif()

# --- Warp-Level Primitives ---
# Enable warp-level intrinsics for shuffle operations (critical for reductions)
# This is enabled by default in modern CUDA but explicit declaration ensures compatibility
list(APPEND CUDA_NVCC_FLAGS "--expt-relaxed-constexpr")

# --- Link-Time Optimization (LTO) ---
# --lto: Enables link-time optimization across compilation units
# Reduces code size and enables cross-function inlining
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    list(APPEND CUDA_NVCC_FLAGS "--lto")
endif()

# --- Occupancy Tuning ---
# --maxrregcount: Limit registers per thread to increase occupancy
# Lower register usage = more concurrent warps = better latency hiding
# Value tuned for feature extraction kernels (typically 32-64)
# Uncomment for specific tuning: list(APPEND CUDA_NVCC_FLAGS "--maxrregcount=48")

# C++ Host Compiler Flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS "-Wall -Wextra -Wpedantic")

# Additional C++ optimizations for host code
# -flto: Link-time optimization for C++ code
# -fno-math-errno: Assume math functions don't set errno (enables vectorization)
# Note: -march is intentionally omitted to support cross-compilation for ARM edge devices
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -flto -fno-math-errno")
endif()

# Apply CUDA flags
string(REPLACE ";" " " CUDA_NVCC_FLAGS_STR "${CUDA_NVCC_FLAGS}")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CUDA_NVCC_FLAGS_STR}")

message(STATUS "CUDA NVCC Flags: ${CUDA_NVCC_FLAGS_STR}")

# =============================================================================
# Find Dependencies
# =============================================================================
find_package(CUDAToolkit REQUIRED)

# =============================================================================
# Source Files
# =============================================================================
set(CUDA_SOURCES
    src/feature_extractor.cu
)

set(CPP_SOURCES
    src/bindings.cpp
)

set(HEADERS
    include/feature_extractor.cuh
)

# =============================================================================
# Library Targets
# =============================================================================

# CUDA Feature Extraction Library (shared for FFI with Rust)
add_library(feature_extractor SHARED
    ${CUDA_SOURCES}
    ${CPP_SOURCES}
    ${HEADERS}
)

# Set include directories
target_include_directories(feature_extractor
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

# Link CUDA runtime
target_link_libraries(feature_extractor
    PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
)

# Set library properties
set_target_properties(feature_extractor PROPERTIES
    # Position Independent Code (required for shared library)
    POSITION_INDEPENDENT_CODE ON
    
    # CUDA separation compilation (for templates across translation units)
    CUDA_SEPARABLE_COMPILATION ON
    
    # Export symbols for FFI
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    
    # Output name without 'lib' prefix for easier FFI binding
    PREFIX ""
    
    # Suffix for clarity
    OUTPUT_NAME "feature_extractor"
)

# =============================================================================
# Executable Target (for standalone testing/profiling)
# =============================================================================

# Optional: Build a test executable for direct kernel profiling
option(BUILD_TEST_EXECUTABLE "Build standalone test executable for profiling" OFF)

if(BUILD_TEST_EXECUTABLE)
    add_executable(kernel_test src/kernel_test.cu)
    target_link_libraries(kernel_test PRIVATE feature_extractor CUDA::cudart)
    set_target_properties(kernel_test PROPERTIES
        CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES}
    )
endif()

# =============================================================================
# Installation Rules
# =============================================================================

install(TARGETS feature_extractor
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES ${HEADERS}
    DESTINATION include
)

# =============================================================================
# Build Summary
# =============================================================================
message(STATUS "")
message(STATUS "=== Compute Kernels Build Configuration ===")
message(STATUS "Version: ${PROJECT_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA ToolKit: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Optimization Flags: ${CUDA_NVCC_FLAGS_STR}")
message(STATUS "===========================================")
message(STATUS "")
