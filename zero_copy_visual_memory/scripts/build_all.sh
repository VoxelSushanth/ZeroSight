#!/bin/bash
# =============================================================================
# Zero-Copy Visual Memory Engine - Global Build Script
# =============================================================================
# 
# This script builds all components of the visual memory engine:
# 1. compute_kernels - CUDA feature extraction library
# 2. memory_server - FAISS gRPC server
# 3. ingestion_engine - Rust V4L2 capture application
#
# Usage: ./build_all.sh [debug|release] [clean]
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_TYPE="${1:-release}"
DO_CLEAN="${2:-}"

echo -e "${BLUE}=================================================${NC}"
echo -e "${BLUE}Zero-Copy Visual Memory Engine - Build Script${NC}"
echo -e "${BLUE}=================================================${NC}"
echo ""

# Validate build type
if [[ "$BUILD_TYPE" != "debug" && "$BUILD_TYPE" != "release" ]]; then
    echo -e "${RED}Error: Invalid build type '$BUILD_TYPE'. Use 'debug' or 'release'.${NC}"
    exit 1
fi

echo -e "${YELLOW}Build Type:${NC} $BUILD_TYPE"
echo -e "${YELLOW}Project Directory:${NC} $PROJECT_DIR"
echo ""

# =============================================================================
# Helper Functions
# =============================================================================

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_dependency() {
    if ! command -v "$1" &> /dev/null; then
        log_warning "Dependency '$1' not found. Some features may not work."
        return 1
    fi
    return 0
}

# =============================================================================
# Check Dependencies
# =============================================================================

log_info "Checking dependencies..."

check_dependency cmake
check_dependency cargo
check_dependency nvcc || log_warning "CUDA not found - compute_kernels will not build"
check_dependency protoc || log_warning "protobuf compiler not found"
check_dependency grpc_cpp_plugin || log_warning "gRPC plugin not found"

echo ""

# =============================================================================
# Build Compute Kernels (CUDA)
# =============================================================================

log_info "Building compute kernels (CUDA)..."

COMPUTE_KERNELS_DIR="$PROJECT_DIR/compute_kernels"
COMPUTE_BUILD_DIR="$COMPUTE_KERNELS_DIR/build"

if [[ "$DO_CLEAN" == "clean" && -d "$COMPUTE_BUILD_DIR" ]]; then
    log_info "Cleaning compute kernels build directory..."
    rm -rf "$COMPUTE_BUILD_DIR"
fi

mkdir -p "$COMPUTE_BUILD_DIR"
cd "$COMPUTE_BUILD_DIR"

cmake .. \
    -DCMAKE_BUILD_TYPE="$(echo $BUILD_TYPE | sed 's/debug/Debug/' | sed 's/release/Release/')" \
    -DCMAKE_CUDA_ARCHITECTURES="75;80;86" \
    -DBUILD_TEST_EXECUTABLE=OFF

cmake --build . --config "$(echo $BUILD_TYPE | sed 's/debug/Debug/' | sed 's/release/Release/')" -j$(nproc)

if [[ $? -eq 0 ]]; then
    log_success "Compute kernels built successfully"
    echo "  Library: $COMPUTE_BUILD_DIR/libfeature_extractor.so"
else
    log_error "Compute kernels build failed"
    exit 1
fi

cd "$PROJECT_DIR"
echo ""

# =============================================================================
# Build Memory Server (C++ / FAISS / gRPC)
# =============================================================================

log_info "Building memory server (C++ / FAISS / gRPC)..."

MEMORY_SERVER_DIR="$PROJECT_DIR/memory_server"
MEMORY_BUILD_DIR="$MEMORY_SERVER_DIR/build"

if [[ "$DO_CLEAN" == "clean" && -d "$MEMORY_BUILD_DIR" ]]; then
    log_info "Cleaning memory server build directory..."
    rm -rf "$MEMORY_BUILD_DIR"
fi

mkdir -p "$MEMORY_BUILD_DIR"
cd "$MEMORY_BUILD_DIR"

cmake .. \
    -DCMAKE_BUILD_TYPE="$(echo $BUILD_TYPE | sed 's/debug/Debug/' | sed 's/release/Release/')" \
    -DENABLE_AVX=ON \
    -DENABLE_AVX2=ON \
    -DENABLE_AVX512=OFF

cmake --build . --config "$(echo $BUILD_TYPE | sed 's/debug/Debug/' | sed 's/release/Release/')" -j$(nproc)

if [[ $? -eq 0 ]]; then
    log_success "Memory server built successfully"
    echo "  Executable: $MEMORY_BUILD_DIR/memory_server"
else
    log_error "Memory server build failed"
    exit 1
fi

cd "$PROJECT_DIR"
echo ""

# =============================================================================
# Build Ingestion Engine (Rust)
# =============================================================================

log_info "Building ingestion engine (Rust)..."

INGESTION_DIR="$PROJECT_DIR/ingestion_engine"

cd "$INGESTION_DIR"

if [[ "$DO_CLEAN" == "clean" ]]; then
    log_info "Cleaning Rust build artifacts..."
    cargo clean
fi

if [[ "$BUILD_TYPE" == "release" ]]; then
    cargo build --release
else
    cargo build
fi

if [[ $? -eq 0 ]]; then
    log_success "Ingestion engine built successfully"
    if [[ "$BUILD_TYPE" == "release" ]]; then
        echo "  Executable: $INGESTION_DIR/target/release/ingestion_engine"
    else
        echo "  Executable: $INGESTION_DIR/target/debug/ingestion_engine"
    fi
else
    log_error "Ingestion engine build failed"
    exit 1
fi

cd "$PROJECT_DIR"
echo ""

# =============================================================================
# Build Summary
# =============================================================================

echo -e "${GREEN}=================================================${NC}"
echo -e "${GREEN}Build Complete!${NC}"
echo -e "${GREEN}=================================================${NC}"
echo ""
echo "Built artifacts:"
echo "  - Compute Kernels:  $COMPUTE_BUILD_DIR/libfeature_extractor.so"
echo "  - Memory Server:    $MEMORY_BUILD_DIR/memory_server"
echo "  - Ingestion Engine: $INGESTION_DIR/target/$BUILD_TYPE/ingestion_engine"
echo ""
echo "To run the system:"
echo "  1. Start memory server:"
echo "     $MEMORY_BUILD_DIR/memory_server --address 0.0.0.0:50051"
echo ""
echo "  2. Start ingestion engine:"
echo "     CAMERA_DEVICE=/dev/video0 $INGESTION_DIR/target/$BUILD_TYPE/ingestion_engine"
echo ""
echo -e "${YELLOW}Note: Ensure CUDA drivers and FAISS are properly installed.${NC}"
echo ""
