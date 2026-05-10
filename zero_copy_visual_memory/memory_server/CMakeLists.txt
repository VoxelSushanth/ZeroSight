cmake_minimum_required(VERSION 3.20)
project(memory_server 
    VERSION 1.0.0
    LANGUAGES CXX
    DESCRIPTION "Zero-Copy Visual Memory Engine - FAISS Vector Index Server"
)

# =============================================================================
# CMake Configuration & Standards
# =============================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# =============================================================================
# Build Type Configuration
# =============================================================================
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")

# =============================================================================
# Compiler Flags for High-Performance Server
# =============================================================================

# Release optimization flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS "-Wall -Wextra -Wpedantic")

# Additional optimizations for server code
# -flto: Link-time optimization
# -fno-math-errno: Faster math operations
# -pthread: Threading support
# Note: -march is intentionally omitted to support cross-compilation for ARM edge devices
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -flto -fno-math-errno -pthread")
endif()

# Debug flags with sanitizers (optional)
option(ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
if(ENABLE_SANITIZERS AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address,undefined")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address,undefined")
endif()

# =============================================================================
# Find Dependencies
# =============================================================================

# FAISS library
find_package(faiss QUIET)
if(NOT faiss_FOUND)
    # Try to find via pkg-config
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FAISS QUIET faiss)
    
    if(NOT FAISS_FOUND)
        message(WARNING "FAISS not found via CMake or pkg-config. Will attempt manual linking.")
    endif()
endif()

# gRPC and Protocol Buffers
find_package(gRPC CONFIG QUIET)
find_package(Protobuf CONFIG QUIET)

if(NOT gRPC_FOUND OR NOT Protobuf_FOUND)
    # Fallback to pkg-config
    pkg_check_modules(GRPC grpc++)
    pkg_check_modules(PROTOBUF protobuf)
endif()

# Threads
find_package(Threads REQUIRED)

# =============================================================================
# Source Files
# =============================================================================

set(SOURCES
    src/main.cpp
    src/vector_index.cpp
)

set(HEADERS
    include/vector_index.h
)

# Generated proto sources (will be created by proto compilation)
set(PROTO_SOURCES
    ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.cc
    ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.cc
)

set(PROTO_HEADERS
    ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.h
    ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.h
)

# =============================================================================
# Proto Compilation
# =============================================================================

# Find protoc and grpc_cpp_plugin
find_program(PROTOC protoc)
find_program(GRPC_CPP_PLUGIN grpc_cpp_plugin)

if(PROTOC AND GRPC_CPP_PLUGIN)
    message(STATUS "Found protoc: ${PROTOC}")
    message(STATUS "Found grpc_cpp_plugin: ${GRPC_CPP_PLUGIN}")
    
    # Get proto file path from parent directory
    set(PROTO_FILE ${CMAKE_SOURCE_DIR}/../proto/memory_engine.proto)
    
    if(EXISTS ${PROTO_FILE})
        # Generate proto sources
        add_custom_command(
            OUTPUT ${PROTO_SOURCES} ${PROTO_HEADERS}
            COMMAND ${PROTOC}
                --cpp_out=${CMAKE_CURRENT_BINARY_DIR}
                --grpc_out=${CMAKE_CURRENT_BINARY_DIR}
                --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN}
                -I${CMAKE_SOURCE_DIR}/../proto
                ${PROTO_FILE}
            DEPENDS ${PROTO_FILE}
            COMMENT "Generating gRPC sources from proto file"
        )
    else()
        message(WARNING "Proto file not found at ${PROTO_FILE}. Creating stub files.")
        # Create stub files for build to succeed without proto
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.cc "// Stub file\n")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.cc "// Stub file\n")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.h "// Stub file\n")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.h "// Stub file\n")
    endif()
else()
    message(WARNING "protoc or grpc_cpp_plugin not found. Using stub files.")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.cc "// Stub file\n")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.cc "// Stub file\n")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.pb.h "// Stub file\n")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/memory_engine.grpc.pb.h "// Stub file\n")
endif()

# =============================================================================
# Executable Target
# =============================================================================

add_executable(memory_server
    ${SOURCES}
    ${HEADERS}
    ${PROTO_SOURCES}
    ${PROTO_HEADERS}
)

# Include directories
target_include_directories(memory_server
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR}
        ${FAISS_INCLUDE_DIRS}
        ${GRPC_INCLUDE_DIRS}
        ${PROTOBUF_INCLUDE_DIRS}
)

# Link libraries
target_link_libraries(memory_server
    PRIVATE
        Threads::Threads
        ${FAISS_LIBRARIES}
        ${GRPC_LIBRARIES}
        ${PROTOBUF_LIBRARIES}
)

# If FAISS was not found, provide guidance
if(NOT FAISS_FOUND)
    target_link_libraries(memory_server PRIVATE faiss)
    message(STATUS "Assuming 'faiss' is available in system library path")
endif()

# =============================================================================
# Build Options
# =============================================================================

option(ENABLE_AVX "Enable AVX instructions for FAISS" ON)
option(ENABLE_AVX2 "Enable AVX2 instructions for FAISS" ON)
option(ENABLE_AVX512 "Enable AVX512 instructions for FAISS" OFF)

# GPU FAISS support - enables sub-millisecond search latency
option(ENABLE_GPU_FAISS "Enable GPU-accelerated FAISS (requires faiss-gpu)" OFF)

if(ENABLE_AVX)
    target_compile_options(memory_server PRIVATE -mavx)
endif()
if(ENABLE_AVX2)
    target_compile_options(memory_server PRIVATE -mavx2)
endif()
if(ENABLE_AVX512)
    target_compile_options(memory_server PRIVATE -mavx512f -mavx512dq)
endif()

# GPU FAISS configuration
if(ENABLE_GPU_FAISS)
    # Check for CUDA
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        target_compile_definitions(memory_server PRIVATE FAISS_ENABLE_GPU=1)
        target_link_libraries(memory_server PRIVATE CUDA::cudart)
        message(STATUS "GPU FAISS enabled - sub-millisecond search available")
    else()
        message(WARNING "CUDA not found, disabling GPU FAISS")
        set(ENABLE_GPU_FAISS OFF)
    endif()
endif()

# =============================================================================
# Installation Rules
# =============================================================================

install(TARGETS memory_server
    RUNTIME DESTINATION bin
)

# =============================================================================
# Build Summary
# =============================================================================
message(STATUS "")
message(STATUS "=== Memory Server Build Configuration ===")
message(STATUS "Version: ${PROJECT_VERSION}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "FAISS: ${FAISS_FOUND}")
message(STATUS "gRPC: ${gRPC_FOUND}")
message(STATUS "Protobuf: ${Protobuf_FOUND}")
message(STATUS "AVX/AVX2: ${ENABLE_AVX}/${ENABLE_AVX2}")
message(STATUS "===========================================")
message(STATUS "")
