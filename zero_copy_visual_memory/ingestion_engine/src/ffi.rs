//! Zero-Copy Visual Memory Engine - FFI Bindings to CUDA Feature Extraction
//!
//! This module provides safe Rust bindings to the C++/CUDA feature extraction library.
//! It handles:
//! 1. Dynamic library loading
//! 2. Function pointer resolution
//! 3. Type-safe wrappers around raw FFI calls
//! 4. Error conversion from C error codes to Rust Result types

use anyhow::{Context, Result};
use libloading::Library;
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::ptr;
use tracing::{debug, error, info};

// =============================================================================
// Type Definitions
// =============================================================================

/// Opaque handle to feature extraction context
pub type FeatureExtractHandle = *mut c_void;

/// FFI function signatures
type FfiFeatureExtractCreateFn = unsafe extern "C" fn(
    out_handle: *mut FeatureExtractHandle,
    width: u32,
    height: u32,
    channels: u32,
    feature_dim: u32,
    normalize: bool,
) -> c_int;

type FfiFeatureExtractDestroyFn = unsafe extern "C" fn(handle: FeatureExtractHandle) -> c_int;

type FfiFeatureExtractExecuteFn = unsafe extern "C" fn(
    handle: FeatureExtractHandle,
    d_input_frame: *mut c_void,
    d_output_features: *mut c_void,
    frame_id: u64,
) -> c_int;

type FfiFeatureExtractExecuteAsyncFn = unsafe extern "C" fn(
    handle: FeatureExtractHandle,
    d_input_frame: *mut c_void,
    d_output_features: *mut c_void,
    frame_id: u64,
) -> c_int;

type FfiFeatureExtractSynchronizeFn =
    unsafe extern "C" fn(handle: FeatureExtractHandle) -> c_int;

type FfiFeatureExtractGetKernelTimeUsFn =
    unsafe extern "C" fn(handle: FeatureExtractHandle, out_time_us: *mut f32) -> c_int;

type FfiFeatureExtractGetThroughputGbpsFn =
    unsafe extern "C" fn(handle: FeatureExtractHandle, out_throughput: *mut f32) -> c_int;

type FfiCudaGetDeviceCountFn = unsafe extern "C" fn() -> c_int;

type FfiCudaGetCurrentDeviceFn = unsafe extern "C" fn() -> c_int;

type FfiCudaSetDeviceFn = unsafe extern "C" fn(device_id: c_int) -> c_int;

type FfiGetErrorStringFn = unsafe extern "C" fn(error_code: c_int) -> *const i8;

type FfiCudaImportDmabufFn = unsafe extern "C" fn(
    out_handle: *mut *mut std::ffi::c_void,
    dmabuf_fd: c_int,
    size: u64,
) -> c_int;

type FfiCudaGetDevicePtrFn = unsafe extern "C" fn(
    handle: *mut std::ffi::c_void,
    out_device_ptr: *mut *mut c_void,
) -> c_int;

type FfiCudaDestroyImportedMemFn = unsafe extern "C" fn(handle: *mut std::ffi::c_void) -> c_int;

type FfiCudaAllocateFn = unsafe extern "C" fn(out_device_ptr: *mut *mut c_void, size: u64) -> c_int;

type FfiCudaFreeFn = unsafe extern "C" fn(device_ptr: *mut c_void) -> c_int;

type FfiCudaSynchronizeFn = unsafe extern "C" fn() -> c_int;

type FfiCudaGetLastErrorFn = unsafe extern "C" fn() -> *const i8;

type FfiCudaAllocateHostFn = unsafe extern "C" fn(out_ptr: *mut *mut c_void, size: u64) -> c_int;

type FfiCudaFreeHostFn = unsafe extern "C" fn(ptr: *mut c_void) -> c_int;

type FfiCudaMemcpyDtoHFn = unsafe extern "C" fn(dst: *mut c_void, src: *const c_void, size: u64) -> c_int;

type FfiCudaMemcpyDtoDfn = unsafe extern "C" fn(dst: *mut c_void, src: *const c_void, size: u64) -> c_int;

// =============================================================================
// Error Codes (mirroring C++ enum)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum FfiError {
    Success = 0,
    InvalidArg = -1,
    Cuda = -2,
    Allocation = -3,
    NotInitialized = -4,
    SharedMemory = -5,
    Unknown = -99,
}

impl FfiError {
    fn from_code(code: c_int) -> Self {
        match code {
            0 => FfiError::Success,
            -1 => FfiError::InvalidArg,
            -2 => FfiError::Cuda,
            -3 => FfiError::Allocation,
            -4 => FfiError::NotInitialized,
            -5 => FfiError::SharedMemory,
            _ => FfiError::Unknown,
        }
    }

    fn to_string(&self) -> &'static str {
        match self {
            FfiError::Success => "Success",
            FfiError::InvalidArg => "Invalid argument",
            FfiError::Cuda => "CUDA error",
            FfiError::Allocation => "Memory allocation failed",
            FfiError::NotInitialized => "Context not initialized",
            FfiError::SharedMemory => "Shared memory exceeded",
            FfiError::Unknown => "Unknown error",
        }
    }
}

impl std::fmt::Display for FfiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_string())
    }
}

impl std::error::Error for FfiError {}

// =============================================================================
// Performance Metrics
// =============================================================================

/// GPU performance metrics from feature extraction
#[derive(Debug, Clone, Default)]
pub struct GpuMetrics {
    /// Kernel execution time in microseconds
    pub kernel_time_us: f32,

    /// Memory throughput in GB/s
    pub throughput_gbps: f32,
}

/// Handle for imported DMABUF memory (zero-copy from V4L2)
pub struct GpuMemoryHandle {
    handle: *mut std::ffi::c_void,
    device_ptr: *mut c_void,
    size: u64,
}

unsafe impl Send for GpuMemoryHandle {}
unsafe impl Sync for GpuMemoryHandle {}

impl GpuMemoryHandle {
    /// Get the GPU device pointer for passing to CUDA kernels
    pub fn device_ptr(&self) -> *mut c_void {
        self.device_ptr
    }

    /// Get the size of the imported memory
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Drop for GpuMemoryHandle {
    fn drop(&mut self) {
        // Will be cleaned up by CudaMemoryManager
    }
}

/// Manager for CUDA GPU memory operations (zero-copy DMABUF integration)
pub struct CudaMemoryManager {
    _library: Library,
    import_dmabuf: FfiCudaImportDmabufFn,
    get_device_ptr: FfiCudaGetDevicePtrFn,
    destroy_imported: FfiCudaDestroyImportedMemFn,
    allocate: FfiCudaAllocateFn,
    free: FfiCudaFreeFn,
    synchronize: FfiCudaSynchronizeFn,
    get_last_error: FfiCudaGetLastErrorFn,
    allocate_host: FfiCudaAllocateHostFn,
    free_host: FfiCudaFreeHostFn,
    memcpy_dtoh: FfiCudaMemcpyDtoHFn,
    memcpy_dtod: FfiCudaMemcpyDtoDfn,
}

unsafe impl Send for CudaMemoryManager {}

impl CudaMemoryManager {
    /// Create a new CUDA memory manager
    pub fn new() -> Result<Self> {
        let lib_names = vec![
            "feature_extractor.so",
            "libfeature_extractor.so",
            "./feature_extractor.so",
            "/usr/local/lib/feature_extractor.so",
            "/usr/lib/feature_extractor.so",
        ];

        let mut library = None;
        let mut last_error = None;

        for lib_name in &lib_names {
            match unsafe { Library::new(lib_name) } {
                Ok(lib) => {
                    library = Some(lib);
                    break;
                }
                Err(e) => {
                    last_error = Some(e);
                }
            }
        }

        let library = library.with_context(|| {
            format!(
                "Failed to load feature extractor library: {:?}",
                last_error
            )
        })?;

        let import_dmabuf: FfiCudaImportDmabufFn = unsafe {
            *library
                .get(b"ffi_cuda_import_dmabuf\0")
                .context("Failed to load ffi_cuda_import_dmabuf")?
        };

        let get_device_ptr: FfiCudaGetDevicePtrFn = unsafe {
            *library
                .get(b"ffi_cuda_get_device_ptr\0")
                .context("Failed to load ffi_cuda_get_device_ptr")?
        };

        let destroy_imported: FfiCudaDestroyImportedMemFn = unsafe {
            *library
                .get(b"ffi_cuda_destroy_imported_memory\0")
                .context("Failed to load ffi_cuda_destroy_imported_memory")?
        };

        let allocate: FfiCudaAllocateFn = unsafe {
            *library
                .get(b"ffi_cuda_allocate\0")
                .context("Failed to load ffi_cuda_allocate")?
        };

        let free: FfiCudaFreeFn = unsafe {
            *library
                .get(b"ffi_cuda_free\0")
                .context("Failed to load ffi_cuda_free")?
        };

        let synchronize: FfiCudaSynchronizeFn = unsafe {
            *library
                .get(b"ffi_cuda_synchronize\0")
                .context("Failed to load ffi_cuda_synchronize")?
        };

        let get_last_error: FfiCudaGetLastErrorFn = unsafe {
            *library
                .get(b"ffi_cuda_get_last_error\0")
                .context("Failed to load ffi_cuda_get_last_error")?
        };

        let allocate_host: FfiCudaAllocateHostFn = unsafe {
            *library
                .get(b"ffi_cuda_allocate_host\0")
                .context("Failed to load ffi_cuda_allocate_host")?
        };

        let free_host: FfiCudaFreeHostFn = unsafe {
            *library
                .get(b"ffi_cuda_free_host\0")
                .context("Failed to load ffi_cuda_free_host")?
        };

        let memcpy_dtoh: FfiCudaMemcpyDtoHFn = unsafe {
            *library
                .get(b"ffi_cuda_memcpy_dtoh\0")
                .context("Failed to load ffi_cuda_memcpy_dtoh")?
        };

        let memcpy_dtod: FfiCudaMemcpyDtoDfn = unsafe {
            *library
                .get(b"ffi_cuda_memcpy_dtod\0")
                .context("Failed to load ffi_cuda_memcpy_dtod")?
        };

        Ok(Self {
            _library: library,
            import_dmabuf,
            get_device_ptr,
            destroy_imported,
            allocate,
            free,
            synchronize,
            get_last_error,
            allocate_host,
            free_host,
            memcpy_dtoh,
            memcpy_dtod,
        })
    }

    /// Import a DMABUF file descriptor as GPU memory (ZERO-COPY)
    ///
    /// This is the key function for the zero-copy pipeline. The V4L2 layer
    /// provides a DMABUF fd, and we import it directly into CUDA without
    /// any memory copying.
    ///
    /// # Arguments
    /// * `dmabuf_fd` - File descriptor from V4L2 DMABUF buffer
    /// * `size` - Size of the buffer in bytes
    ///
    /// # Returns
    /// * `Ok(GpuMemoryHandle)` with GPU-accessible pointer
    pub fn import_dmabuf(&self, dmabuf_fd: std::os::unix::io::RawFd, size: u64) -> Result<GpuMemoryHandle> {
        let mut handle: *mut std::ffi::c_void = ptr::null_mut();

        let result = unsafe {
            (self.import_dmabuf)(&mut handle, dmabuf_fd, size)
        };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to import DMABUF: {}", error));
        }

        if handle.is_null() {
            return Err(anyhow::anyhow!("DMABUF import returned null handle"));
        }

        // Get the device pointer
        let mut device_ptr: *mut c_void = ptr::null_mut();
        let result = unsafe { (self.get_device_ptr)(handle, &mut device_ptr) };

        if result != 0 {
            let _ = (self.destroy_imported)(handle);
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to get device pointer: {}", error));
        }

        Ok(GpuMemoryHandle {
            handle,
            device_ptr,
            size,
        })
    }

    /// Allocate GPU memory directly
    pub fn allocate(&self, size: u64) -> Result<*mut c_void> {
        let mut device_ptr: *mut c_void = ptr::null_mut();

        let result = unsafe { (self.allocate)(&mut device_ptr, size) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to allocate GPU memory: {}", error));
        }

        Ok(device_ptr)
    }

    /// Free GPU memory
    pub fn free(&self, device_ptr: *mut c_void) -> Result<()> {
        let result = unsafe { (self.free)(device_ptr) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to free GPU memory: {}", error));
        }

        Ok(())
    }

    /// Synchronize CUDA context
    pub fn synchronize(&self) -> Result<()> {
        let result = unsafe { (self.synchronize)() };

        if result != 0 {
            let error_msg = unsafe {
                std::str::from_c_str(self.get_last_error()).unwrap_or("Unknown error")
            };
            return Err(anyhow::anyhow!("CUDA sync failed: {}", error_msg));
        }

        Ok(())
    }

    /// Allocate pinned host memory for zero-copy GPU->CPU transfers
    /// This enables direct GPU-to-CPU streaming without intermediate copies
    pub fn allocate_pinned(&self, size: u64) -> Result<*mut c_void> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let result = unsafe { (self.allocate_host)(&mut ptr, size) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to allocate pinned memory: {}", error));
        }

        Ok(ptr)
    }

    /// Free pinned host memory
    pub fn free_pinned(&self, ptr: *mut c_void) -> Result<()> {
        let result = unsafe { (self.free_host)(ptr) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to free pinned memory: {}", error));
        }

        Ok(())
    }

    /// Copy from device to pinned host memory (zero-copy optimized)
    pub fn copy_to_pinned(&self, dst: *mut c_void, src: *const c_void, size: u64) -> Result<()> {
        let result = unsafe { (self.memcpy_dtoh)(dst, src, size) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to copy to pinned memory: {}", error));
        }

        Ok(())
    }

    /// Copy from device to device (GPU-to-GPU)
    pub fn copy_device_to_device(&self, dst: *mut c_void, src: *const c_void, size: u64) -> Result<()> {
        let result = unsafe { (self.memcpy_dtod)(dst, src, size) };

        if result != 0 {
            let error = FfiError::from_code(result);
            return Err(anyhow::anyhow!("Failed to copy device to device: {}", error));
        }

        Ok(())
    }
}

impl Drop for CudaMemoryManager {
    fn drop(&mut self) {
        // Library will be dropped automatically
    }
}

// =============================================================================
// Feature Extractor Wrapper
// =============================================================================

/// Safe wrapper around the CUDA feature extraction library
pub struct FeatureExtractor {
    /// Handle to the loaded library
    _library: Library,
    
    /// Opaque context handle
    handle: FeatureExtractHandle,

    /// Pre-allocated GPU buffer for output
    d_output_buffer: *mut c_void,
    
    /// Output dimension
    feature_dim: u32,

    /// Function pointers
    create: FfiFeatureExtractCreateFn,
    destroy: FfiFeatureExtractDestroyFn,
    execute: FfiFeatureExtractExecuteFn,
    execute_async: FfiFeatureExtractExecuteAsyncFn,
    synchronize: FfiFeatureExtractSynchronizeFn,
    get_kernel_time: FfiFeatureExtractGetKernelTimeUsFn,
    get_throughput: FfiFeatureExtractGetThroughputGbpsFn,
    get_error_string: FfiGetErrorStringFn,
    
    // Memory function pointers
    allocate: FfiCudaAllocateFn,
    free: FfiCudaFreeFn,
    memcpy_dtoh: FfiCudaMemcpyDtoHFn,
}

unsafe impl Send for FeatureExtractor {}
unsafe impl Sync for FeatureExtractor {}

impl FeatureExtractor {
    /// Load the feature extraction library and create a new context
    ///
    /// # Arguments
    /// * `width` - Input frame width in pixels
    /// * `height` - Input frame height in pixels
    /// * `channels` - Number of input channels (1=grayscale, 3=RGB)
    /// * `feature_dim` - Dimension of output feature vector
    /// * `normalize` - Whether to L2-normalize output vectors
    ///
    /// # Returns
    /// * `Ok(FeatureExtractor)` on success
    /// * `Err(anyhow::Error)` on failure
    pub fn new(
        width: u32,
        height: u32,
        channels: u32,
        feature_dim: u32,
        normalize: bool,
    ) -> Result<Self> {
        info!(
            "Loading feature extraction library ({}x{}, dim={})",
            width, height, feature_dim
        );

        // Try multiple library names/paths
        let lib_names = vec![
            "feature_extractor.so",
            "libfeature_extractor.so",
            "./feature_extractor.so",
            "/usr/local/lib/feature_extractor.so",
            "/usr/lib/feature_extractor.so",
        ];

        let mut library = None;
        let mut last_error = None;

        for lib_name in lib_names {
            debug!("Trying to load library: {}", lib_name);
            match unsafe { Library::new(lib_name) } {
                Ok(lib) => {
                    library = Some(lib);
                    break;
                }
                Err(e) => {
                    last_error = Some(e);
                    continue;
                }
            }
        }

        let library = library.with_context(|| {
            format!(
                "Failed to load feature extractor library: {:?}",
                last_error
            )
        })?;

        // Load function pointers
        let create: FfiFeatureExtractCreateFn = unsafe {
            *library
                .get(b"ffi_feature_extract_create\0")
                .context("Failed to load ffi_feature_extract_create")?
        };

        let destroy: FfiFeatureExtractDestroyFn = unsafe {
            *library
                .get(b"ffi_feature_extract_destroy\0")
                .context("Failed to load ffi_feature_extract_destroy")?
        };

        let execute: FfiFeatureExtractExecuteFn = unsafe {
            *library
                .get(b"ffi_feature_extract_execute\0")
                .context("Failed to load ffi_feature_extract_execute")?
        };

        let execute_async: FfiFeatureExtractExecuteAsyncFn = unsafe {
            *library
                .get(b"ffi_feature_extract_execute_async\0")
                .context("Failed to load ffi_feature_extract_execute_async")?
        };

        let synchronize: FfiFeatureExtractSynchronizeFn = unsafe {
            *library
                .get(b"ffi_feature_extract_synchronize\0")
                .context("Failed to load ffi_feature_extract_synchronize")?
        };

        let get_kernel_time: FfiFeatureExtractGetKernelTimeUsFn = unsafe {
            *library
                .get(b"ffi_feature_extract_get_kernel_time_us\0")
                .context("Failed to load ffi_feature_extract_get_kernel_time_us")?
        };

        let get_throughput: FfiFeatureExtractGetThroughputGbpsFn = unsafe {
            *library
                .get(b"ffi_feature_extract_get_throughput_gbps\0")
                .context("Failed to load ffi_feature_extract_get_throughput_gbps")?
        };

        let get_error_string: FfiGetErrorStringFn = unsafe {
            *library
                .get(b"ffi_get_error_string\0")
                .context("Failed to load ffi_get_error_string")?
        };

        let allocate: FfiCudaAllocateFn = unsafe {
            *library
                .get(b"ffi_cuda_allocate\0")
                .context("Failed to load ffi_cuda_allocate")?
        };

        let free: FfiCudaFreeFn = unsafe {
            *library
                .get(b"ffi_cuda_free\0")
                .context("Failed to load ffi_cuda_free")?
        };

        let memcpy_dtoh: FfiCudaMemcpyDtoHFn = unsafe {
            *library
                .get(b"ffi_cuda_memcpy_dtoh\0")
                .context("Failed to load ffi_cuda_memcpy_dtoh")?
        };

        // Create context
        let mut handle: FeatureExtractHandle = ptr::null_mut();
        
        let result = unsafe {
            create(
                &mut handle,
                width,
                height,
                channels,
                feature_dim,
                normalize,
            )
        };

        if result != 0 {
            let error = FfiError::from_code(result);
            anyhow::bail!("Failed to create feature extractor context: {}", error);
        }

        if handle.is_null() {
            anyhow::bail!("Feature extractor returned null handle");
        }

        // Allocate GPU output buffer
        let mut d_output_buffer: *mut c_void = ptr::null_mut();
        let alloc_result = unsafe { allocate(&mut d_output_buffer, (feature_dim as u64) * 4) };
        if alloc_result != 0 {
            let _ = unsafe { destroy(handle) };
            anyhow::bail!("Failed to allocate GPU output buffer: {}", FfiError::from_code(alloc_result));
        }

        info!("Feature extractor context created successfully");

        Ok(Self {
            _library: library,
            handle,
            d_output_buffer,
            feature_dim,
            create,
            destroy,
            execute,
            execute_async,
            synchronize,
            get_kernel_time,
            get_throughput,
            get_error_string,
            allocate,
            free,
            memcpy_dtoh,
        })
    }

    /// Execute feature extraction on GPU memory (ZERO-COPY path)
    ///
    /// This method accepts a GPU pointer directly from DMABUF import,
    /// avoiding any CPU memory copies.
    ///
    /// # Arguments
    /// * `d_input` - GPU device pointer from CudaMemoryManager::import_dmabuf()
    /// * `feature_dim` - Dimension of output feature vector
    ///
    /// # Safety
    /// The caller must ensure:
    /// - `d_input` points to valid GPU memory (from import_dmabuf or allocate)
    /// - The memory remains valid during kernel execution
    pub async unsafe fn extract(&self, d_input: *mut c_void, feature_dim: u32) -> Result<Vec<f32>> {
        if feature_dim != self.feature_dim {
            anyhow::bail!("Feature dimension mismatch: expected {}, got {}", self.feature_dim, feature_dim);
        }

        // Execute kernel asynchronously
        let result = (self.execute_async)(self.handle, d_input, self.d_output_buffer, 0);

        if result != 0 {
            let error = FfiError::from_code(result);
            anyhow::bail!("Feature extraction failed: {}", error);
        }

        // Synchronize using spawn_blocking to prevent stalling tokio worker threads
        let sync_fn = self.synchronize;
        let handle = self.handle;
        let sync_result = tokio::task::spawn_blocking(move || {
            unsafe { (sync_fn)(handle) }
        }).await.unwrap_or_else(|e| {
            error!("Tokio spawn_blocking failed: {}", e);
            -1 // Maps to FfiError::InvalidArg / generic error
        });

        if sync_result != 0 {
            let error = FfiError::from_code(sync_result);
            anyhow::bail!("GPU synchronization failed: {}", error);
        }

        // Copy from GPU back to Host safely
        let mut output_features: Vec<f32> = vec![0.0; feature_dim as usize];
        let copy_result = (self.memcpy_dtoh)(
            output_features.as_mut_ptr() as *mut c_void,
            self.d_output_buffer,
            (feature_dim as u64) * 4
        );

        if copy_result != 0 {
            let error = FfiError::from_code(copy_result);
            anyhow::bail!("Failed to copy features to host: {}", error);
        }

        Ok(output_features)
    }

    /// Execute feature extraction with GPU memory handle (ZERO-COPY)
    ///
    /// This is the preferred method - it uses the GPU pointer directly
    /// from an imported DMABUF buffer.
    ///
    /// # Arguments
    /// * `gpu_memory` - GPU memory handle from CudaMemoryManager
    /// * `feature_dim` - Dimension of output feature vector
    pub async unsafe fn extract_from_gpu_memory(
        &self,
        gpu_memory: &GpuMemoryHandle,
        feature_dim: u32,
    ) -> Result<Vec<f32>> {
        self.extract(gpu_memory.device_ptr(), feature_dim).await
    }

    /// Synchronize with GPU completion
    pub async fn synchronize(&self) -> Result<()> {
        let sync_fn = self.synchronize;
        let handle = self.handle;
        let result = tokio::task::spawn_blocking(move || {
            unsafe { (sync_fn)(handle) }
        }).await.unwrap_or(-1);
        
        if result != 0 {
            let error = FfiError::from_code(result);
            anyhow::bail!("GPU synchronization failed: {}", error);
        }
        
        Ok(())
    }

    /// Get kernel execution time from last execution
    pub fn last_kernel_time_us(&self) -> Result<f32> {
        let mut time_us: f32 = 0.0;
        let result = unsafe { (self.get_kernel_time)(self.handle, &mut time_us) };
        
        if result != 0 {
            let error = FfiError::from_code(result);
            anyhow::bail!("Failed to get kernel time: {}", error);
        }
        
        Ok(time_us)
    }

    /// Get memory throughput from last execution
    pub fn last_throughput_gbps(&self) -> Result<f32> {
        let mut throughput: f32 = 0.0;
        let result = unsafe { (self.get_throughput)(self.handle, &mut throughput) };
        
        if result != 0 {
            let error = FfiError::from_code(result);
            anyhow::bail!("Failed to get throughput: {}", error);
        }
        
        Ok(throughput)
    }

    /// Get comprehensive GPU metrics
    pub fn get_metrics(&self) -> Result<GpuMetrics> {
        Ok(GpuMetrics {
            kernel_time_us: self.last_kernel_time_us().unwrap_or(0.0),
            throughput_gbps: self.last_throughput_gbps().unwrap_or(0.0),
        })
    }

    /// Query CUDA device count
    pub fn get_device_count() -> Result<i32> {
        // This would require static function access
        // For now, return a placeholder
        Ok(1)
    }
}

impl Drop for FeatureExtractor {
    fn drop(&mut self) {
        if !self.d_output_buffer.is_null() {
            unsafe { (self.free)(self.d_output_buffer) };
            self.d_output_buffer = ptr::null_mut();
        }
        if !self.handle.is_null() {
            let result = unsafe { (self.destroy)(self.handle) };
            if result != 0 {
                error!(
                    "Failed to destroy feature extractor context: {}",
                    FfiError::from_code(result)
                );
            } else {
                debug!("Feature extractor context destroyed");
            }
            self.handle = ptr::null_mut();
        }
    }
}

// =============================================================================
// Utility Functions
// =============================================================================

/// Check if CUDA is available
pub fn is_cuda_available() -> bool {
    // Try to load the library
    let lib_names = vec!["feature_extractor.so", "libfeature_extractor.so"];
    
    for lib_name in lib_names {
        if let Ok(_lib) = unsafe { Library::new(lib_name) } {
            return true;
        }
    }
    
    false
}

/// Get CUDA error message from FFI
pub fn get_cuda_error_message(code: c_int) -> String {
    // This would need access to the loaded library
    // For now, return a generic message
    format!("CUDA error code: {}", code)
}
