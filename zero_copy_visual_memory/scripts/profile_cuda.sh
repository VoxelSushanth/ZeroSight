#!/bin/bash
# =============================================================================
# Zero-Copy Visual Memory Engine - CUDA Profiling Script
# =============================================================================
# 
# This script runs NVIDIA Nsight Compute (ncu) to profile the feature extraction
# CUDA kernel. It captures detailed metrics including:
# - Memory throughput and bandwidth utilization
# - Cache hit rates (L1, L2)
# - Register pressure and occupancy
# - Warp execution efficiency
# - Instruction mix and throughput
#
# Prerequisites:
# - NVIDIA Nsight Compute installed
# - Root/sudo privileges (required for ncu)
# - Running GPU with compute capability 7.0+
#
# Usage: sudo ./profile_cuda.sh [kernel_name] [output_dir]
# =============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
KERNEL_NAME="${1:-spp_feature_kernel}"
OUTPUT_DIR="${2:-$PROJECT_DIR/profile_results}"
COMPUTE_KERNELS_DIR="$PROJECT_DIR/compute_kernels"

echo -e "${BLUE}=================================================${NC}"
echo -e "${BLUE}Zero-Copy Visual Memory Engine - CUDA Profiler${NC}"
echo -e "${BLUE}=================================================${NC}"
echo ""

# Check prerequisites
echo -e "${YELLOW}Checking prerequisites...${NC}"

if ! command -v ncu &> /dev/null; then
    echo -e "${RED}Error: NVIDIA Nsight Compute (ncu) not found.${NC}"
    echo "Please install from: https://developer.nvidia.com/nsight-compute"
    exit 1
fi

if [[ $EUID -ne 0 ]]; then
    echo -e "${RED}Warning: ncu typically requires root privileges.${NC}"
    echo "Consider running with: sudo $0"
fi

if ! nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: NVIDIA driver not detected.${NC}"
    exit 1
fi

echo -e "${GREEN}Prerequisites OK${NC}"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Get GPU info
echo -e "${CYAN}GPU Information:${NC}"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
echo ""

# =============================================================================
# Test Application Setup
# =============================================================================

echo -e "${YELLOW}Setting up test application...${NC}"

# Build test executable if it doesn't exist
TEST_EXECUTABLE="$COMPUTE_KERNELS_DIR/build/kernel_test"

if [[ ! -f "$TEST_EXECUTABLE" ]]; then
    echo "Building test executable..."
    
    BUILD_DIR="$COMPUTE_KERNELS_DIR/build"
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    
    cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST_EXECUTABLE=ON
    cmake --build . --config Release -j$(nproc)
    
    cd "$PROJECT_DIR"
fi

if [[ ! -f "$TEST_EXECUTABLE" ]]; then
    echo -e "${RED}Error: Test executable not found at $TEST_EXECUTABLE${NC}"
    exit 1
fi

echo -e "${GREEN}Test executable ready: $TEST_EXECUTABLE${NC}"
echo ""

# =============================================================================
# Profiling Configuration
# =============================================================================

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROFILE_OUTPUT="$OUTPUT_DIR/profile_${KERNEL_NAME}_${TIMESTAMP}"

echo -e "${CYAN}Profiling Configuration:${NC}"
echo "  Kernel:        $KERNEL_NAME"
echo "  Output:        ${PROFILE_OUTPUT}.ncu-rep"
echo "  Metrics:       Comprehensive (memory, cache, occupancy)"
echo ""

# =============================================================================
# Run Nsight Compute
# =============================================================================

echo -e "${YELLOW}Starting profiling run...${NC}"
echo "This may take several minutes depending on kernel complexity."
echo ""

# Nsight Compute command with comprehensive metrics
ncu \
    --set full \
    --target-processes all \
    --launch-skip 0 \
    --launch-count 1 \
    --page raw \
    --import-source yes \
    --force-overwrite \
    --output "$PROFILE_OUTPUT" \
    --metrics \
        "dram__throughput.avg.pct_of_peak_sustained_elapsed," \
        "l1tex__throughput.avg.pct_of_peak_sustained_elapsed," \
        "l2tex__throughput.avg.pct_of_peak_sustained_elapsed," \
        "sm__warps_active.avg.pct_of_peak_sustained_elapsed," \
        "sm__occupancy.avg.pct," \
        "gpu__time_duration.sum," \
        "inst_replay_overhead," \
        "dram__bytes_read.sum," \
        "dram__bytes_write.sum," \
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum," \
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum," \
        "smsp__cycles_active.avg.pct_of_peak_sustained_elapsed," \
        "smsp__inst_executed.sum," \
        "smsp__thread_inst_executed_per_warpclock.max," \
        "smsp__warp_issue_stalled_memory_barriers_per_warpcycle.pct_of_peak_sustained_elapsed," \
        "smsp__warp_issue_stalled_memory_throttle_per_warpcycle.pct_of_peak_sustured_elapsed," \
        "smsp__warp_issue_stalled_no_instruction_per_warpcycle.pct_of_peak_sustained_elapsed," \
        "smsp__warp_issue_stalled_not_selected_per_warpcycle.pct_of_peak_sustained_elapsed," \
        "smsp__warp_issue_stalled_wait_per_warpcycle.pct_of_peak_sustained_elapsed" \
    "$TEST_EXECUTABLE"

if [[ $? -eq 0 ]]; then
    echo -e "${GREEN}Profiling completed successfully!${NC}"
else
    echo -e "${RED}Profiling failed. Check ncu output for details.${NC}"
    exit 1
fi

echo ""

# =============================================================================
# Generate Summary Report
# =============================================================================

echo -e "${YELLOW}Generating summary report...${NC}"

REPORT_FILE="$PROFILE_OUTPUT_summary.txt"

{
    echo "=================================================="
    echo "CUDA Kernel Profiling Summary Report"
    echo "=================================================="
    echo ""
    echo "Kernel Name: $KERNEL_NAME"
    echo "Timestamp:   $(date)"
    echo "Profile:     ${PROFILE_OUTPUT}.ncu-rep"
    echo ""
    echo "=================================================="
    echo "Key Metrics"
    echo "=================================================="
    echo ""
    
    # Extract key metrics using ncu --print-gpu-trace
    echo "GPU Trace Summary:"
    ncu --print-gpu-trace "$PROFILE_OUTPUT.nCU-rep" 2>/dev/null || true
    
    echo ""
    echo "=================================================="
    echo "Memory Throughput Analysis"
    echo "=================================================="
    echo ""
    
    # Memory metrics
    ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed \
        --print-summary "$PROFILE_OUTPUT.nCU-rep" 2>/dev/null || true
    
    echo ""
    echo "=================================================="
    echo "Cache Performance"
    echo "=================================================="
    echo ""
    
    # Cache metrics
    ncu --metrics l1tex__throughput.avg.pct_of_peak_sustained_elapsed,l2tex__throughput.avg.pct_of_peak_sustained_elapsed \
        --print-summary "$PROFILE_OUTPUT.nCU-rep" 2>/dev/null || true
    
    echo ""
    echo "=================================================="
    echo "Occupancy and Warp Efficiency"
    echo "=================================================="
    echo ""
    
    # Occupancy metrics
    ncu --metrics sm__occupancy.avg.pct,sm__warps_active.avg.pct_of_peak_sustained_elapsed \
        --print-summary "$PROFILE_OUTPUT.nCU-rep" 2>/dev/null || true
    
    echo ""
    echo "=================================================="
    echo "Recommendations"
    echo "=================================================="
    echo ""
    echo "Based on the profiling data, consider the following optimizations:"
    echo ""
    echo "1. MEMORY THROUGHPUT < 80%:"
    echo "   - Improve memory coalescing in global loads/stores"
    echo "   - Use shared memory tiling for repeated accesses"
    echo "   - Consider using async copy operations (Hopper+)"
    echo ""
    echo "2. OCCUPANCY < 75%:"
    echo "   - Reduce register usage per thread"
    echo "   - Decrease shared memory per block"
    echo "   - Adjust block dimensions for better SM utilization"
    echo ""
    echo "3. WARP EFFICIENCY < 90%:"
    echo "   - Reduce branch divergence within warps"
    echo "   - Use warp-level primitives (__shfl_sync)"
    echo "   - Align thread workloads"
    echo ""
    echo "4. HIGH REGISTER PRESSURE:"
    echo "   - Use --maxrregcount compiler flag"
    echo "   - Spill less frequently accessed variables"
    echo "   - Consider using smaller data types"
    echo ""
    
} > "$REPORT_FILE"

echo -e "${GREEN}Summary report saved to: $REPORT_FILE${NC}"
echo ""

# =============================================================================
# Optional: Generate Comparative Profile
# =============================================================================

echo -e "${YELLOW}Optional: Generating comparative analysis...${NC}"
echo ""
echo "To compare with previous profiles, run:"
echo "  ncu --compare $PROFILE_OUTPUT.nCU-rep <previous_profile>.ncu-rep"
echo ""

# =============================================================================
# Cleanup and Final Summary
# =============================================================================

echo -e "${BLUE}=================================================${NC}"
echo -e "${BLUE}Profiling Complete${NC}"
echo -e "${BLUE}=================================================${NC}"
echo ""
echo "Output files:"
echo "  - Raw profile:  ${PROFILE_OUTPUT}.ncu-rep"
echo "  - Summary:      $REPORT_FILE"
echo ""
echo "To view results in GUI:"
echo "  ncu-ui ${PROFILE_OUTPUT}.ncu-rep &"
echo ""
echo "To analyze specific metrics:"
echo "  ncu --metrics <metric_name> --print-summary ${PROFILE_OUTPUT}.ncu-rep"
echo ""
