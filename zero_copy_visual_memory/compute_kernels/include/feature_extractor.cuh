/**
 * @file feature_extractor.cuh
 * @brief Zero-Copy Visual Memory Engine - CUDA Feature Extraction Kernel Interface
 * 
 * This header defines the interface for GPU-accelerated feature extraction kernels
 * optimized for sub-millisecond latency on autonomous edge devices.
 * 
 * Key Design Principles:
 * 1. Zero-Copy Memory: Operates directly on DMABUF-mapped GPU memory
 * 2. Warp-Level Optimization: Uses shuffle instructions for intra-warp communication
 * 3. Shared Memory Tiling: Maximizes L1 cache utilization
 * 4. Register Pressure Control: Balances occupancy with per-thread register usage
 */

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Configuration Constants
// =============================================================================

// Default kernel launch configuration
#define FEATURE_EXTRACT_BLOCK_DIM_X 32
#define FEATURE_EXTRACT_BLOCK_DIM_Y 8
#define FEATURE_EXTRACT_GRID_DIM_X(width) (((width) + FEATURE_EXTRACT_BLOCK_DIM_X - 1) / FEATURE_EXTRACT_BLOCK_DIM_X)
#define FEATURE_EXTRACT_GRID_DIM_Y(height) (((height) + FEATURE_EXTRACT_BLOCK_DIM_Y - 1) / FEATURE_EXTRACT_BLOCK_DIM_Y)

// Feature vector dimensions (compile-time configurable)
#define FEATURE_DIM_128 128
#define FEATURE_DIM_256 256
#define FEATURE_DIM_512 512

// Default feature dimension
#ifndef DEFAULT_FEATURE_DIM
#define DEFAULT_FEATURE_DIM FEATURE_DIM_256
#endif

// Shared memory tile size for spatial processing
#define TILE_DIM 16
#define TILE_SIZE (TILE_DIM * TILE_DIM)

// Warp size (CUDA hardware constant)
#define WARP_SIZE 32

// =============================================================================
// Data Structures
// =============================================================================

/**
 * @brief Feature extraction configuration parameters
 */
typedef struct {
    // Input image dimensions
    uint32_t width;
    uint32_t height;
    uint32_t channels;  // Typically 1 (grayscale) or 3 (RGB)
    
    // Output feature vector dimension
    uint32_t feature_dim;
    
    // Processing mode
    bool normalize_output;      // L2-normalize output vectors
    bool use_shared_memory;     // Enable shared memory tiling
    bool enable_warp_shuffle;   // Use warp shuffle for reductions
    
    // Kernel tuning parameters
    uint32_t block_dim_x;
    uint32_t block_dim_y;
    
} FeatureExtractConfig;

/**
 * @brief Performance metrics structure (returned after kernel execution)
 */
typedef struct {
    // Execution time in microseconds
    float kernel_time_us;
    
    // Memory throughput in GB/s
    float mem_throughput_gbps;
    
    // Occupancy percentage
    float occupancy_pct;
    
    // Register usage per thread
    int registers_per_thread;
    
    // Shared memory usage in bytes
    int shared_mem_bytes;
    
} FeatureExtractMetrics;

/**
 * @brief Context structure for maintaining kernel state
 */
typedef struct {
    // Configuration
    FeatureExtractConfig config;
    
    // CUDA stream for async operations
    cudaStream_t stream;
    
    // Pre-allocated events for timing (reused across frames to avoid allocation overhead)
    cudaEvent_t timing_event_start;
    cudaEvent_t timing_event_stop;
    
    // Device memory pointers (zero-copy mapped)
    void* d_input_frame;
    void* d_output_features;
    
    // Temporary workspace (if needed)
    void* d_workspace;
    size_t workspace_size;
    
    // Metrics from last execution
    FeatureExtractMetrics last_metrics;
    
    // Initialization flag
    bool initialized;
    
} FeatureExtractContext;

// =============================================================================
// Core API Functions
// =============================================================================

/**
 * @brief Initialize the feature extraction context
 * 
 * @param ctx Pointer to context structure to initialize
 * @param config Configuration parameters
 * @return cudaSuccess on success, error code otherwise
 */
cudaError_t feature_extract_init(FeatureExtractContext* ctx, const FeatureExtractConfig* config);

/**
 * @brief Execute feature extraction on a zero-copy mapped frame
 * 
 * This is the main kernel entry point. The input frame must be mapped to GPU
 * memory via DMABUF or cudaMallocMapped before calling this function.
 * 
 * @param ctx Initialized context structure
 * @param d_input_frame Device pointer to input frame (zero-copy mapped)
 * @param d_output_features Device pointer to output feature vector array
 * @param frame_id Frame identifier for profiling
 * @return cudaSuccess on success, error code otherwise
 */
cudaError_t feature_extract_execute(FeatureExtractContext* ctx, 
                                     void* d_input_frame,
                                     void* d_output_features,
                                     uint64_t frame_id);

/**
 * @brief Synchronize and retrieve performance metrics
 * 
 * @param ctx Context structure
 * @param metrics Output metrics structure
 * @return cudaSuccess on success, error code otherwise
 */
cudaError_t feature_extract_get_metrics(FeatureExtractContext* ctx, 
                                         FeatureExtractMetrics* metrics);

/**
 * @brief Cleanup and release resources
 * 
 * @param ctx Context structure to cleanup
 * @return cudaSuccess on success, error code otherwise
 */
cudaError_t feature_extract_destroy(FeatureExtractContext* ctx);

// =============================================================================
// Low-Level Kernel Launch Functions (for advanced usage)
// =============================================================================

/**
 * @brief Launch raw CUDA kernel without context management
 * 
 * For users who want direct control over kernel launches.
 * 
 * @param d_input Input frame device pointer
 * @param d_output Output features device pointer
 * @param width Input frame width
 * @param height Input frame height
 * @param channels Input frame channels
 * @param feature_dim Output feature dimension
 * @param stream CUDA stream (can be 0 for default stream)
 * @return cudaSuccess on success, error code otherwise
 */
cudaError_t launch_feature_extract_kernel_raw(const void* d_input,
                                               void* d_output,
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t channels,
                                               uint32_t feature_dim,
                                               cudaStream_t stream);

// =============================================================================
// Utility Functions
// =============================================================================

/**
 * @brief Get CUDA error string (wrapper around cudaGetErrorString)
 */
const char* get_cuda_error_string(cudaError_t error);

/**
 * @brief Check CUDA error and return error code (library-safe, no exit)
 * @return cudaSuccess on success, the error code on failure
 */
#define CUDA_CHECK(call) \
    ({ \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, get_cuda_error_string(err)); \
        } \
        err; \
    })

#ifdef __cplusplus
}
#endif

// =============================================================================
// C++ Helper Classes (when compiled with C++)
// =============================================================================

#ifdef __cplusplus

#include <memory>
#include <stdexcept>

namespace visual_memory {

/**
 * @brief RAII wrapper for FeatureExtractContext
 */
class FeatureExtractor {
public:
    explicit FeatureExtractor(const FeatureExtractConfig& config) {
        auto err = feature_extract_init(&ctx_, &config);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("Failed to initialize feature extractor: ") + 
                                   get_cuda_error_string(err));
        }
    }
    
    ~FeatureExtractor() {
        if (ctx_.initialized) {
            feature_extract_destroy(&ctx_);
        }
    }
    
    // Non-copyable, movable
    FeatureExtractor(const FeatureExtractor&) = delete;
    FeatureExtractor& operator=(const FeatureExtractor&) = delete;
    FeatureExtractor(FeatureExtractor&& other) noexcept : ctx_(other.ctx_) {
        other.ctx_.initialized = false;
    }
    FeatureExtractor& operator=(FeatureExtractor&& other) noexcept {
        if (this != &other) {
            if (ctx_.initialized) {
                feature_extract_destroy(&ctx_);
            }
            ctx_ = other.ctx_;
            other.ctx_.initialized = false;
        }
        return *this;
    }
    
    /**
     * @brief Execute feature extraction
     */
    cudaError_t execute(void* d_input, void* d_output, uint64_t frame_id) {
        return feature_extract_execute(&ctx_, d_input, d_output, frame_id);
    }
    
    /**
     * @brief Get last execution metrics
     */
    const FeatureExtractMetrics& metrics() const {
        return ctx_.last_metrics;
    }
    
private:
    FeatureExtractContext ctx_;
};

} // namespace visual_memory

#endif // __cplusplus
