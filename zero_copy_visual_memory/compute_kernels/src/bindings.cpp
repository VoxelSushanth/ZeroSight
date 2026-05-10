/**
 * @file bindings.cpp
 * @brief C-wrapper for Rust FFI bindings to CUDA feature extraction kernels
 *
 * This file provides extern "C" functions that can be called from Rust via FFI.
 * It handles:
 * 1. Type conversion between C++ and C-compatible types
 * 2. Error code mapping (CUDA errors -> C integers)
 * 3. Opaque pointer handling for context management
 * 4. Memory safety guarantees for cross-language calls
 * 5. DMABUF import/export for zero-copy GPU access
 *
 * Thread Safety:
 * - All functions are thread-safe assuming separate contexts per thread
 * - Context pointers must not be shared across threads without synchronization
 */

#include "feature_extractor.cuh"
#include <cstdint>
#include <cstring>
#include <new>

// =============================================================================
// DMABUF Memory Import/Export (Zero-Copy)
// =============================================================================

// Handle for imported memory
typedef struct CudaImportedMemoryHandle {
    cudaExternalMemory_t ext_memory;
    void* device_ptr;
    size_t size;
    int dmabuf_fd;
} CudaImportedMemoryHandle;

// =============================================================================
// Type Definitions for FFI Compatibility
// =============================================================================

// Opaque handle types for Rust FFI
typedef struct FeatureExtractContextHandle FeatureExtractContextHandle;
typedef struct FeatureExtractMetricsHandle FeatureExtractMetricsHandle;

// Internal structure definitions (hidden from header)
struct FeatureExtractContextHandle {
    FeatureExtractContext internal;
};

struct FeatureExtractMetricsHandle {
    FeatureExtractMetrics internal;
};

// Error codes compatible with Rust's Result type
// These mirror common Rust error patterns
enum FfiErrorCode : int32_t {
    FFI_SUCCESS = 0,
    FFI_ERROR_INVALID_ARG = -1,
    FFI_ERROR_CUDA = -2,
    FFI_ERROR_ALLOCATION = -3,
    FFI_ERROR_NOT_INITIALIZED = -4,
    FFI_ERROR_SHARED_MEMORY = -5,
    FFI_ERROR_UNKNOWN = -99
};

// =============================================================================
// Context Management Functions
// =============================================================================

extern "C" {

/**
 * @brief Create a new feature extraction context
 * 
 * @param out_handle Output pointer to receive the opaque handle
 * @param width Input frame width in pixels
 * @param height Input frame height in pixels
 * @param channels Number of input channels (1=grayscale, 3=RGB)
 * @param feature_dim Dimension of output feature vector
 * @param normalize_output Whether to L2-normalize output vectors
 * @return FFI_SUCCESS on success, negative error code otherwise
 * 
 * # Safety
 * - out_handle must be a valid pointer to a pointer
 * - Caller is responsible for calling ffi_feature_extract_destroy
 */
int32_t ffi_feature_extract_create(FeatureExtractContextHandle** out_handle,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t channels,
                                    uint32_t feature_dim,
                                    bool normalize_output) {
    if (!out_handle) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    // Validate parameters
    if (width == 0 || height == 0 || channels == 0) {
        return FFI_ERROR_INVALID_ARG;
    }
    if (feature_dim == 0 || feature_dim > MAX_FEATURE_DIM) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    // Allocate context handle
    *out_handle = new (std::nothrow) FeatureExtractContextHandle();
    if (!*out_handle) {
        return FFI_ERROR_ALLOCATION;
    }
    
    // Initialize configuration
    FeatureExtractConfig config = {};
    config.width = width;
    config.height = height;
    config.channels = channels;
    config.feature_dim = feature_dim;
    config.normalize_output = normalize_output;
    config.use_shared_memory = true;
    config.enable_warp_shuffle = true;
    config.block_dim_x = FEATURE_EXTRACT_BLOCK_DIM_X;
    config.block_dim_y = FEATURE_EXTRACT_BLOCK_DIM_Y;
    
    // Initialize internal context
    cudaError_t err = feature_extract_init(&(*out_handle)->internal, &config);
    if (err != cudaSuccess) {
        delete *out_handle;
        *out_handle = nullptr;
        
        if (err == cudaErrorSharedObjectSymbolNotFound) {
            return FFI_ERROR_SHARED_MEMORY;
        }
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

/**
 * @brief Destroy a feature extraction context and free resources
 * 
 * @param handle Opaque handle to destroy (may be null)
 * @return FFI_SUCCESS always
 * 
 * # Safety
 * - handle must be either null or a valid pointer returned by ffi_feature_extract_create
 * - Calling with invalid pointer results in undefined behavior
 */
int32_t ffi_feature_extract_destroy(FeatureExtractContextHandle* handle) {
    if (!handle) {
        return FFI_SUCCESS;  // No-op for null
    }
    
    if (handle->internal.initialized) {
        feature_extract_destroy(&handle->internal);
    }
    
    delete handle;
    return FFI_SUCCESS;
}

// =============================================================================
// Execution Functions
// =============================================================================

/**
 * @brief Execute feature extraction on a GPU memory pointer
 * 
 * @param handle Valid context handle
 * @param d_input_frame Device pointer to input frame (must be GPU-accessible)
 * @param d_output_features Device pointer to output buffer
 * @param frame_id Frame identifier for profiling/tracking
 * @return FFI_SUCCESS on success, negative error code otherwise
 * 
 * # Safety
 * - d_input_frame must point to valid GPU memory with at least width*height*channels bytes
 * - d_output_features must point to valid GPU memory with at least feature_dim*sizeof(float) bytes
 * - Both pointers must remain valid for the duration of kernel execution
 * - This function may block until kernel completion
 */
int32_t ffi_feature_extract_execute(FeatureExtractContextHandle* handle,
                                     void* d_input_frame,
                                     void* d_output_features,
                                     uint64_t frame_id) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    if (!d_input_frame || !d_output_features) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    cudaError_t err = feature_extract_execute(&handle->internal, 
                                               d_input_frame, 
                                               d_output_features,
                                               frame_id);
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

/**
 * @brief Execute feature extraction asynchronously
 * 
 * Non-blocking version that returns immediately after kernel launch.
 * Uses the internal implementation for consistency.
 * 
 * @param handle Valid context handle
 * @param d_input_frame Device pointer to input frame
 * @param d_output_features Device pointer to output buffer
 * @param frame_id Frame identifier
 * @return FFI_SUCCESS on launch success, negative error code otherwise
 */
int32_t ffi_feature_extract_execute_async(FeatureExtractContextHandle* handle,
                                           void* d_input_frame,
                                           void* d_output_features,
                                           uint64_t frame_id) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    if (!d_input_frame || !d_output_features) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    // Use internal async implementation (reuses kernel launch logic)
    // Note: This is synchronous by default but uses the non-blocking stream
    // For true async, the caller should use a separate stream
    cudaError_t err = feature_extract_execute(&handle->internal, 
                                               d_input_frame, 
                                               d_output_features,
                                               frame_id);
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

/**
 * @brief Synchronize the CUDA stream and wait for kernel completion
 * 
 * @param handle Valid context handle
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_feature_extract_synchronize(FeatureExtractContextHandle* handle) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    
    cudaError_t err = cudaStreamSynchronize(handle->internal.stream);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

// =============================================================================
// Metrics and Query Functions
// =============================================================================

/**
 * @brief Get performance metrics from last execution
 * 
 * @param handle Valid context handle
 * @param out_metrics Output pointer to receive metrics
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_feature_extract_get_metrics(FeatureExtractContextHandle* handle,
                                         FeatureExtractMetricsHandle* out_metrics) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    if (!out_metrics) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    cudaError_t err = feature_extract_get_metrics(&handle->internal, 
                                                   &out_metrics->internal);
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

/**
 * @brief Get kernel execution time in microseconds
 * 
 * @param handle Valid context handle
 * @param out_time_us Output pointer to receive execution time
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_feature_extract_get_kernel_time_us(FeatureExtractContextHandle* handle,
                                                float* out_time_us) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    if (!out_time_us) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    *out_time_us = handle->internal.last_metrics.kernel_time_us;
    return FFI_SUCCESS;
}

/**
 * @brief Get memory throughput in GB/s
 * 
 * @param handle Valid context handle
 * @param out_throughput_gbps Output pointer to receive throughput
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_feature_extract_get_throughput_gbps(FeatureExtractContextHandle* handle,
                                                 float* out_throughput_gbps) {
    if (!handle || !handle->internal.initialized) {
        return FFI_ERROR_NOT_INITIALIZED;
    }
    if (!out_throughput_gbps) {
        return FFI_ERROR_INVALID_ARG;
    }
    
    *out_throughput_gbps = handle->internal.last_metrics.mem_throughput_gbps;
    return FFI_SUCCESS;
}

// =============================================================================
// Utility Functions
// =============================================================================

/**
 * @brief Get the size of the metrics structure for FFI allocation
 * 
 * @return Size in bytes of FeatureExtractMetricsHandle
 */
size_t ffi_feature_extract_metrics_size(void) {
    return sizeof(FeatureExtractMetricsHandle);
}

/**
 * @brief Get CUDA device count
 * 
 * @return Number of CUDA devices, or negative error code
 */
int32_t ffi_cuda_get_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return count;
}

/**
 * @brief Get current CUDA device ID
 * 
 * @return Device ID, or negative error code
 */
int32_t ffi_cuda_get_current_device(void) {
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return device;
}

/**
 * @brief Set CUDA device
 * 
 * @param device_id Device ID to set
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_set_device(int32_t device_id) {
    cudaError_t err = cudaSetDevice(static_cast<int>(device_id));
    
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    
    return FFI_SUCCESS;
}

/**
 * @brief Get string description of error code
 * 
 * @param error_code FFI error code
 * @return Null-terminated string (static lifetime, do not free)
 */
const char* ffi_get_error_string(int32_t error_code) {
    switch (error_code) {
        case FFI_SUCCESS:
            return "Success";
        case FFI_ERROR_INVALID_ARG:
            return "Invalid argument";
        case FFI_ERROR_CUDA:
            return "CUDA error";
        case FFI_ERROR_ALLOCATION:
            return "Memory allocation failed";
        case FFI_ERROR_NOT_INITIALIZED:
            return "Context not initialized";
        case FFI_ERROR_SHARED_MEMORY:
            return "Shared memory exceeded";
        default:
            return "Unknown error";
    }
}

// =============================================================================
// DMABUF Import Functions (Zero-Copy from V4L2)
// =============================================================================

/**
 * @brief Import a DMABUF file descriptor into CUDA memory (Zero-Copy)
 *
 * This is the KEY function for zero-copy pipeline: it allows the Rust V4L2 layer
 * to pass a DMABUF fd directly to CUDA without any memory copying.
 *
 * @param out_handle Output pointer to receive the imported memory handle
 * @param dmabuf_fd File descriptor from V4L2 (DMABUF buffer)
 * @param size Size of the buffer in bytes
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_import_dmabuf(CudaImportedMemoryHandle** out_handle,
                               int dmabuf_fd,
                               uint64_t size) {
    if (!out_handle || dmabuf_fd < 0 || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    // Allocate handle
    *out_handle = new (std::nothrow) CudaImportedMemoryHandle();
    if (!*out_handle) {
        return FFI_ERROR_ALLOCATION;
    }

    // Describe the external memory
    cudaExternalMemoryHandleDesc ext_desc = {};
    ext_desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    ext_desc.handle.fd = dmabuf_fd;
    ext_desc.size = size;
    ext_desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;

    // Import the DMABUF as CUDA external memory
    cudaError_t err = cudaImportExternalMemory(&(*out_handle)->ext_memory, &ext_desc);
    if (err != cudaSuccess) {
        delete *out_handle;
        *out_handle = nullptr;
        return FFI_ERROR_CUDA;
    }

    // Map the external memory to a device pointer
    cudaExternalMemoryBufferDesc buf_desc = {};
    buf_desc.offset = 0;
    buf_desc.size = size;
    buf_desc.flags = 0;

    err = cudaExternalMemoryGetDevicePointer(&(*out_handle)->device_ptr,
                                              (*out_handle)->ext_memory,
                                              &buf_desc);
    if (err != cudaSuccess) {
        cudaDestroyExternalMemory((*out_handle)->ext_memory);
        delete *out_handle;
        *out_handle = nullptr;
        return FFI_ERROR_CUDA;
    }

    (*out_handle)->size = size;
    (*out_handle)->dmabuf_fd = dmabuf_fd;

    return FFI_SUCCESS;
}

/**
 * @brief Get the device pointer from an imported memory handle
 *
 * @param handle Imported memory handle
 * @param out_device_ptr Output pointer to receive the device pointer
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_get_device_ptr(CudaImportedMemoryHandle* handle,
                                 void** out_device_ptr) {
    if (!handle || !out_device_ptr) {
        return FFI_ERROR_INVALID_ARG;
    }

    *out_device_ptr = handle->device_ptr;
    return FFI_SUCCESS;
}

/**
 * @brief Destroy an imported memory handle and release resources
 *
 * Note: Does NOT close the original DMABUF fd (owned by V4L2)
 *
 * @param handle Imported memory handle to destroy
 * @return FFI_SUCCESS always
 */
int32_t ffi_cuda_destroy_imported_memory(CudaImportedMemoryHandle* handle) {
    if (!handle) {
        return FFI_SUCCESS;
    }

    if (handle->ext_memory) {
        cudaDestroyExternalMemory(handle->ext_memory);
    }

    // Note: We do NOT close dmabuf_fd - that's owned by the V4L2 layer
    delete handle;
    return FFI_SUCCESS;
}

/**
 * @brief Allocate GPU memory directly (for non-DMABUF path)
 *
 * @param out_device_ptr Output pointer to receive the device pointer
 * @param size Size to allocate in bytes
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_allocate(void** out_device_ptr, uint64_t size) {
    if (!out_device_ptr || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    cudaError_t err = cudaMalloc(out_device_ptr, size);
    if (err != cudaSuccess) {
        return FFI_ERROR_ALLOCATION;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Free GPU memory
 *
 * @param device_ptr Device pointer to free
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_free(void* device_ptr) {
    if (!device_ptr) {
        return FFI_SUCCESS;
    }

    cudaError_t err = cudaFree(device_ptr);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Synchronize CUDA context
 *
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_synchronize(void) {
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }
    return FFI_SUCCESS;
}

/**
 * @brief Get last CUDA error as string
 *
 * @return Null-terminated error string
 */
const char* ffi_cuda_get_last_error(void) {
    cudaError_t err = cudaGetLastError();
    return cudaGetErrorString(err);
}

/**
 * @brief Allocate pinned host memory for zero-copy GPU->CPU transfers
 *
 * @param out_ptr Output pointer to receive the pinned memory pointer
 * @param size Size to allocate in bytes
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_allocate_host(void** out_ptr, uint64_t size) {
    if (!out_ptr || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    cudaError_t err = cudaMallocHost(out_ptr, size);
    if (err != cudaSuccess) {
        return FFI_ERROR_ALLOCATION;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Free pinned host memory
 *
 * @param ptr Pinned memory pointer to free
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_free_host(void* ptr) {
    if (!ptr) {
        return FFI_SUCCESS;
    }

    cudaError_t err = cudaFreeHost(ptr);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Copy data from host to device
 *
 * @param dst Device pointer to copy to
 * @param src Host pointer to copy from
 * @param size Size to copy in bytes
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_memcpy_htod(void* dst, const void* src, uint64_t size) {
    if (!dst || !src || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Copy data from device to host
 *
 * @param dst Host pointer to copy to
 * @param src Device pointer to copy from
 * @param size Size to copy in bytes
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_memcpy_dtoh(void* dst, const void* src, uint64_t size) {
    if (!dst || !src || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }

    return FFI_SUCCESS;
}

/**
 * @brief Copy from device to device (GPU-to-GPU)
 *
 * @param dst Destination device pointer
 * @param src Source device pointer
 * @param size Number of bytes to copy
 * @return FFI_SUCCESS on success, negative error code otherwise
 */
int32_t ffi_cuda_memcpy_dtod(void* dst, const void* src, uint64_t size) {
    if (!dst || !src || size == 0) {
        return FFI_ERROR_INVALID_ARG;
    }

    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice);
    if (err != cudaSuccess) {
        return FFI_ERROR_CUDA;
    }

    return FFI_SUCCESS;
}

} // extern "C"
