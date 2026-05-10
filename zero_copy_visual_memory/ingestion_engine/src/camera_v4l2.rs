//! Zero-Copy Visual Memory Engine - V4L2 Camera Capture with DMABUF
//!
//! This module implements zero-copy frame capture using Linux V4L2 API.
//! It supports both traditional mmap and modern DMABUF for direct GPU memory mapping.
//!
//! Key Features:
//! - Zero-copy buffer management (no userspace copies)
//! - DMABUF support for direct GPU memory access
//! - Epoll-based async capture (no busy-waiting)
//! - Buffer queuing and dequeuing with minimal latency

use anyhow::{Context, Result};
use libc::{c_int, c_void, size_t, mmap, munmap, PROT_READ, PROT_WRITE, MAP_SHARED};
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll, Waker};
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

// Epoll constants
const EPOLL_SIZE_HINT: usize = 1;
const EPOLL_TIMEOUT_MS: i32 = 1000; // 1 second timeout
const EPOLLIN: u32 = 0x001;
const EPOLLPRI: u32 = 0x002;
const EPOLLERR: u32 = 0x008;
const EPOLLHUP: u32 = 0x010;

// V4L2 events
const V4L2_EVENT_EOS: u32 = 0;
const V4L2_EVENT_VSYNC: u32 = 1;

/// V4L2 buffer types
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
pub enum BufferType {
    VideoCapture = 1,  // V4L2_BUF_TYPE_VIDEO_CAPTURE
}

/// V4L2 memory types
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
pub enum MemoryType {
    Mmap = 1,      // V4L2_MEMORY_MMAP
    Dmabuf = 4,    // V4L2_MEMORY_DMABUF
    UserPtr = 2,   // V4L2_MEMORY_USERPTR
}

/// Camera configuration
#[derive(Debug, Clone)]
pub struct CameraConfig {
    /// Device path (e.g., "/dev/video0")
    pub device: String,
    
    /// Frame width in pixels
    pub width: u32,
    
    /// Frame height in pixels
    pub height: u32,
    
    /// Frames per second
    pub fps: u32,
    
    /// Use DMABUF for zero-copy (requires kernel >= 4.15)
    pub use_dmabuf: bool,
}

/// Represents a captured frame with zero-copy buffer access
pub struct CapturedFrame {
    /// Frame sequence number
    pub frame_id: u64,
    
    /// Timestamp in nanoseconds (monotonic)
    pub timestamp_ns: u64,
    
    /// Width in pixels
    pub width: u32,
    
    /// Height in pixels
    pub height: u32,
    
    /// Bytes per line (stride)
    pub stride: u32,
    
    /// Buffer length in bytes
    pub buffer_len: usize,
    
    /// Pointer to buffer data (valid until frame is returned)
    pub data_ptr: *mut c_void,
    
    /// Buffer index
    pub buffer_index: u32,
}

impl CapturedFrame {
    /// Get the buffer as a slice
    /// 
    /// # Safety
    /// The caller must ensure the frame is not returned to the camera
    /// while this slice is in use.
    pub unsafe fn as_slice(&self) -> &[u8] {
        if self.data_ptr.is_null() {
            return &[];
        }
        std::slice::from_raw_parts(self.data_ptr as *const u8, self.buffer_len)
    }
    
    /// Get the buffer as a mutable slice
    /// 
    /// # Safety
    /// The caller must ensure the frame is not returned to the camera
    /// while this slice is in use.
    pub unsafe fn as_slice_mut(&mut self) -> &mut [u8] {
        if self.data_ptr.is_null() {
            return &mut [];
        }
        std::slice::from_raw_parts_mut(self.data_ptr as *mut u8, self.buffer_len)
    }
}

impl Drop for CapturedFrame {
    fn drop(&mut self) {
        // Close DMABUF fd if valid
        if self.dmabuf_fd >= 0 {
            unsafe {
                libc::close(self.dmabuf_fd);
            }
        }
    }
}

/// Internal buffer representation
#[derive(Clone)]
struct V4L2Buffer {
    index: u32,
    length: usize,
    data_ptr: *mut c_void,
    dmabuf_fd: RawFd,
}

unsafe impl Send for V4L2Buffer {}
unsafe impl Sync for V4L2Buffer {}

/// V4L2 camera capture handle
pub struct V4L2Capture {
    /// Device file descriptor
    fd: RawFd,
    
    /// Camera configuration
    config: CameraConfig,
    
    /// Allocated buffers
    buffers: Vec<V4L2Buffer>,
    
    /// Current buffer queue index
    queued_count: usize,
    
    /// Frame counter
    frame_count: u64,
    
    /// Pixel format (FourCC code)
    pixel_format: u32,
    
    /// Bytes per pixel
    bytes_per_pixel: u32,
}

// V4L2 constants (from linux/videodev2.h)
const V4L2_CAP_STREAMING: u32 = 0x04000000;
const V4L2_CID_AUTO_WHITE_BALANCE: u32 = 0x00980918;
const V4L2_CID_AUTO_GAIN: u32 = 0x00980912;
const V4L2_CID_EXPOSURE_AUTO: u32 = 0x0098094f;
const V4L2_EXPOSURE_MANUAL: i32 = 1;

// Pixel formats
const V4L2_PIX_FMT_RGB24: u32 = 0x32424752;  // RGB24
const V4L2_PIX_FMT_YUV420: u32 = 0x32315559; // YUV420
const V4L2_PIX_FMT_MJPEG: u32 = 0x47504A4D;  // MJPEG

impl V4L2Capture {
    /// Create a new V4L2 capture instance
    pub fn new(config: &CameraConfig) -> Result<Self> {
        info!("Opening V4L2 device: {}", config.device);
        
        // Open device
        let device_path = std::ffi::CString::new(config.device.as_str())?;
        let fd = unsafe {
            libc::open(device_path.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK)
        };
        
        if fd < 0 {
            anyhow::bail!("Failed to open {}: errno={}", config.device, std::io::Error::last_os_error());
        }
        
        debug!("Opened device with fd={}", fd);
        
        let mut capture = Self {
            fd,
            config: config.clone(),
            buffers: Vec::new(),
            queued_count: 0,
            frame_count: 0,
            pixel_format: V4L2_PIX_FMT_RGB24,
            bytes_per_pixel: 3,  // RGB24
        };
        
        // Query capabilities
        capture.query_capabilities()?;
        
        // Set format
        capture.set_format()?;
        
        // Set framerate
        capture.set_framerate()?;
        
        // Disable auto settings for consistent exposure
        capture.disable_auto_settings();
        
        // Allocate buffers
        capture.allocate_buffers()?;
        
        // Queue all buffers before starting the stream
        capture.queue_all_buffers()?;
        
        // Start streaming
        capture.start_streaming()?;
        
        info!("V4L2 capture initialized: {}x{} @ {}fps", 
              config.width, config.height, config.fps);
        
        Ok(capture)
    }
    
    /// Query device capabilities
    fn query_capabilities(&self) -> Result<()> {
        let mut caps: v4l2_capability = unsafe { std::mem::zeroed() };
        
        let ret = unsafe {
            ioctl(self.fd, VIDIOC_QUERYCAP, &mut caps as *mut _ as *mut c_void)
        };
        
        if ret < 0 {
            anyhow::bail!("Failed to query capabilities: {}", std::io::Error::last_os_error());
        }
        
        debug!("Driver: {:?}", caps.driver);
        debug!("Card: {:?}", caps.card);
        debug!("Bus: {:?}", caps.bus_info);
        
        if caps.capabilities & V4L2_CAP_STREAMING == 0 {
            anyhow::bail!("Device does not support streaming");
        }
        
        Ok(())
    }
    
    /// Set video format
    fn set_format(&mut self) -> Result<()> {
        let mut fmt: v4l2_format = unsafe { std::mem::zeroed() };
        
        fmt.type_ = BufferType::VideoCapture as u32;
        fmt.fmt.pix.width = self.config.width;
        fmt.fmt.pix.height = self.config.height;
        fmt.fmt.pix.pixelformat = self.pixel_format;
        fmt.fmt.pix.field = 0;  // V4L2_FIELD_NONE
        
        let ret = unsafe {
            ioctl(self.fd, VIDIOC_S_FMT, &mut fmt as *mut _ as *mut c_void)
        };
        
        if ret < 0 {
            anyhow::bail!("Failed to set format: {}", std::io::Error::last_os_error());
        }
        
        // Update actual format (driver may adjust)
        self.config.width = fmt.fmt.pix.width;
        self.config.height = fmt.fmt.pix.height;
        
        debug!("Format set: {}x{} (stride={})", 
               fmt.fmt.pix.width, fmt.fmt.pix.height, fmt.fmt.pix.bytesperline);
        
        Ok(())
    }
    
    /// Set framerate
    fn set_framerate(&self) -> Result<()> {
        let mut params: v4l2_streamparm = unsafe { std::mem::zeroed() };
        
        params.type_ = BufferType::VideoCapture as u32;
        
        let ret = unsafe {
            ioctl(self.fd, VIDIOC_G_PARM, &mut params as *mut _ as *mut c_void)
        };
        
        if ret < 0 {
            warn!("Failed to get stream parameters, continuing anyway");
            return Ok(());
        }
        
        // Set framerate
        if params.parm.capture.capability & 0x1000 != 0 {  // V4L2_CAP_TIMEPERFRAME
            params.parm.capture.timeperframe.numerator = 1;
            params.parm.capture.timeperframe.denominator = self.config.fps;
            
            let ret = unsafe {
                ioctl(self.fd, VIDIOC_S_PARM, &mut params as *mut _ as *mut c_void)
            };
            
            if ret < 0 {
                warn!("Failed to set framerate: {}", std::io::Error::last_os_error());
            } else {
                debug!("Framerate set to {} fps", self.config.fps);
            }
        }
        
        Ok(())
    }
    
    /// Disable automatic camera settings
    fn disable_auto_settings(&self) {
        // Try to disable auto white balance
        let ctrl = v4l2_control {
            id: V4L2_CID_AUTO_WHITE_BALANCE,
            value: 0,
        };
        unsafe {
            ioctl(self.fd, VIDIOC_S_CTRL, &ctrl as *const _ as *mut c_void);
        }
        
        // Try to disable auto gain
        let ctrl = v4l2_control {
            id: V4L2_CID_AUTO_GAIN,
            value: 0,
        };
        unsafe {
            ioctl(self.fd, VIDIOC_S_CTRL, &ctrl as *const _ as *mut c_void);
        }
        
        // Try to set manual exposure
        let ctrl = v4l2_control {
            id: V4L2_CID_EXPOSURE_AUTO,
            value: V4L2_EXPOSURE_MANUAL,
        };
        unsafe {
            ioctl(self.fd, VIDIOC_S_CTRL, &ctrl as *const _ as *mut c_void);
        }
        
        debug!("Auto settings disabled");
    }
    
    /// Allocate capture buffers
    fn allocate_buffers(&mut self) -> Result<()> {
        const BUFFER_COUNT: u32 = 4;  // Triple buffering + 1

        debug!("Allocating {} buffers", BUFFER_COUNT);

        // Request buffers
        let mut req: v4l2_requestbuffers = unsafe { std::mem::zeroed() };
        req.count = BUFFER_COUNT;
        req.type_ = BufferType::VideoCapture as u32;

        if self.config.use_dmabuf {
            req.memory = MemoryType::Dmabuf as u32;
        } else {
            req.memory = MemoryType::Mmap as u32;
        }

        let ret = unsafe {
            ioctl(self.fd, VIDIOC_REQBUFS, &mut req as *mut _ as *mut c_void)
        };

        if ret < 0 {
            anyhow::bail!("Failed to request buffers: {}", std::io::Error::last_os_error());
        }

        if req.count < 2 {
            anyhow::bail!("Insufficient buffer memory: only {} buffers available", req.count);
        }

        debug!("Requested {} buffers", req.count);

        // Query each buffer
        for i in 0..req.count {
            let mut buf: v4l2_buffer = unsafe { std::mem::zeroed() };
            buf.index = i;
            buf.type_ = BufferType::VideoCapture as u32;
            buf.memory = req.memory;

            let ret = unsafe {
                ioctl(self.fd, VIDIOC_QUERYBUF, &mut buf as *mut _ as *mut c_void)
            };

            if ret < 0 {
                anyhow::bail!("Failed to query buffer {}: {}", i, std::io::Error::last_os_error());
            }

            let buffer_len = buf.length as usize;

            // Map buffer into userspace (for MMAP mode)
            let data_ptr = if req.memory == MemoryType::Mmap as u32 {
                unsafe {
                    mmap(
                        ptr::null_mut(),
                        buffer_len,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.fd,
                        buf.m.offset as size_t,
                    )
                }
            } else {
                ptr::null_mut()  // DMABUF will be handled separately
            };

            if data_ptr == libc::MAP_FAILED as *mut c_void && req.memory == MemoryType::Mmap as u32 {
                anyhow::bail!("Failed to mmap buffer {}: {}", i, std::io::Error::last_os_error());
            }

            // For DMABUF mode, export the buffer to get a file descriptor
            let mut dmabuf_fd = -1;
            if self.config.use_dmabuf {
                dmabuf_fd = self.export_buffer_dmabuf(i)?;
                debug!("Exported DMABUF fd={} for buffer {}", dmabuf_fd, i);
            }

            self.buffers.push(V4L2Buffer {
                index: i,
                length: buffer_len,
                data_ptr,
                dmabuf_fd,
            });

            debug!("Buffer {}: length={}, ptr={:?}, dmabuf_fd={}", i, buffer_len, data_ptr, dmabuf_fd);
        }

        Ok(())
    }

    /// Export a buffer as DMABUF file descriptor
    fn export_buffer_dmabuf(&self, buffer_index: u32) -> Result<RawFd> {
        let mut expbuf: v4l2_exportbuffer = unsafe { std::mem::zeroed() };
        expbuf.type_ = BufferType::VideoCapture as u32;
        expbuf.index = buffer_index;
        expbuf.flags = 0;  // Read/write access

        let ret = unsafe {
            ioctl(self.fd, VIDIOC_EXPBUF, &mut expbuf as *mut _ as *mut c_void)
        };

        if ret < 0 {
            anyhow::bail!("Failed to export buffer {} as DMABUF: {}", buffer_index, std::io::Error::last_os_error());
        }

        Ok(expbuf.fd)
    }
    
    /// Start video streaming
    fn start_streaming(&self) -> Result<()> {
        let mut type_: u32 = BufferType::VideoCapture as u32;
        
        let ret = unsafe {
            ioctl(self.fd, VIDIOC_STREAMON, &mut type_ as *mut _ as *mut c_void)
        };
        
        if ret < 0 {
            anyhow::bail!("Failed to start streaming: {}", std::io::Error::last_os_error());
        }
        
        debug!("Streaming started");
        Ok(())
    }
    
    /// Queue all buffers for capture
    fn queue_all_buffers(&mut self) -> Result<()> {
        for buffer in &self.buffers {
            self.queue_buffer(buffer.index)?;
        }
        self.queued_count = self.buffers.len();
        Ok(())
    }
    
    /// Queue a single buffer
    fn queue_buffer(&self, index: u32) -> Result<()> {
        let mut buf: v4l2_buffer = unsafe { std::mem::zeroed() };
        buf.index = index;
        buf.type_ = BufferType::VideoCapture as u32;
        buf.memory = if self.config.use_dmabuf {
            MemoryType::Dmabuf as u32
        } else {
            MemoryType::Mmap as u32
        };
        
        let ret = unsafe {
            ioctl(self.fd, VIDIOC_QBUF, &mut buf as *mut _ as *mut c_void)
        };
        
        if ret < 0 {
            anyhow::bail!("Failed to queue buffer {}: {}", index, std::io::Error::last_os_error());
        }
        
        Ok(())
    }
    
    /// Capture a frame using epoll (efficient event-driven I/O)
    ///
    /// This replaces the busy-wait loop with proper kernel event notification.
    /// The thread sleeps until a frame is available, then wakes up.
    pub async fn capture_frame(&mut self) -> Result<CapturedFrame> {
        // Ensure at least one buffer is queued
        if self.queued_count == 0 {
            anyhow::bail!("No buffers queued for capture");
        }

        // Create epoll instance
        let epoll_fd = unsafe {
            libc::epoll_create1(0)
        };

        if epoll_fd < 0 {
            anyhow::bail!("Failed to create epoll instance");
        }

        // Add V4L2 fd to epoll set
        let mut event = libc::epoll_event {
            events: EPOLLIN | EPOLLPRI,
            u64: 0,
        };

        let ret = unsafe {
            libc::epoll_ctl(epoll_fd, libc::EPOLL_CTL_ADD, self.fd, &mut event)
        };

        if ret < 0 {
            unsafe { libc::close(epoll_fd) };
            anyhow::bail!("Failed to add fd to epoll");
        }

        // Wait for frame to become available (with timeout)
        let mut events = [libc::epoll_event { events: 0, u64: 0 }];

        let timeout_ms = if self.config.fps > 0 {
            // Timeout based on expected frame time, with small buffer
            (2000 / self.config.fps) as i32
        } else {
            EPOLL_TIMEOUT_MS
        };

        let num_events = unsafe {
            libc::epoll_wait(epoll_fd, &mut events, 1, timeout_ms)
        };

        unsafe { libc::close(epoll_fd) };

        if num_events <= 0 {
            if num_events == 0 {
                return Err(anyhow::anyhow!("Frame capture timeout - no frame available"));
            }
            return Err(anyhow::anyhow!("Epoll error: {}", std::io::Error::last_os_error()));
        }

        // Check for error events
        if events[0].events & (EPOLLERR | EPOLLHUP) != 0 {
            return Err(anyhow::anyhow!("V4L2 device error or hangup"));
        }

        // Now dequeue the buffer (should succeed since data is available)
        let mut buf: v4l2_buffer = unsafe { std::mem::zeroed() };
        buf.type_ = BufferType::VideoCapture as u32;
        buf.memory = if self.config.use_dmabuf {
            MemoryType::Dmabuf as u32
        } else {
            MemoryType::Mmap as u32
        };

        let ret = unsafe {
            ioctl(self.fd, VIDIOC_DQBUF, &mut buf as *mut _ as *mut c_void)
        };

        if ret < 0 {
            anyhow::bail!("Failed to dequeue buffer: {}", std::io::Error::last_os_error());
        }

        self.queued_count -= 1;

        let buffer = &self.buffers[buf.index as usize];

        // Get timestamp
        let timestamp_ns = ((buf.timestamp.tv_sec as u64) * 1_000_000_000) +
                           ((buf.timestamp.tv_usec as u64) * 1_000);

        self.frame_count += 1;

        Ok(CapturedFrame {
            frame_id: self.frame_count,
            timestamp_ns,
            width: self.config.width,
            height: self.config.height,
            stride: self.config.width * self.bytes_per_pixel,
            buffer_len: buffer.length,
            data_ptr: buffer.data_ptr,
            dmabuf_fd: buffer.dmabuf_fd,
        })
    }

    /// Capture a frame with zero-copy DMABUF support
    ///
    /// This method returns the DMABUF file descriptor directly so it can be
    /// passed to CUDA for zero-copy GPU access.
    pub async fn capture_frame_dmabuf(&mut self) -> Result<CapturedFrame> {
        // Ensure DMABUF mode is enabled
        if !self.config.use_dmabuf {
            anyhow::bail!("DMABUF not enabled in camera config");
        }

        // Use the same epoll-based capture
        self.capture_frame().await
    }
    
    /// Return a buffer to the camera after processing
    pub fn return_buffer(&mut self, frame: CapturedFrame) -> Result<()> {
        self.queue_buffer(frame.index)?;
        self.queued_count += 1;
        Ok(())
    }
    
    /// Get total frames captured
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }
}

impl Drop for V4L2Capture {
    fn drop(&mut self) {
        info!("Shutting down V4L2 capture");
        
        // Stop streaming
        let mut type_: u32 = BufferType::VideoCapture as u32;
        unsafe {
            ioctl(self.fd, VIDIOC_STREAMOFF, &mut type_ as *mut _ as *mut c_void);
        }
        
        // Unmap buffers
        for buffer in &self.buffers {
            if !buffer.data_ptr.is_null() {
                unsafe {
                    munmap(buffer.data_ptr, buffer.length);
                }
            }
        }
        
        // Close device
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
        
        debug!("V4L2 capture shut down");
    }
}

// V4L2 structures (simplified versions of linux/videodev2.h)
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus_info: [u8; 32],
    version: u32,
    capabilities: u32,
    device_caps: u32,
    reserved: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_format {
    type_: u32,
    fmt: v4l2_format_union,
    reserved: [u8; 28],
}

#[repr(C)]
union v4l2_format_union {
    pix: v4l2_pix_format,
    raw_data: [u8; 200],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_pix_format {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_requestbuffers {
    count: u32,
    type_: u32,
    memory: u32,
    capabilities: u32,
    reserved: [u32; 1],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_buffer {
    index: u32,
    type_: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: timeval,
    timecode: v4l2_timecode,
    sequence: u32,
    memory: u32,
    m: v4l2_buffer_m_union,
    length: u32,
    reserved2: u32,
    reserved: u32,
}

#[repr(C)]
union v4l2_buffer_m_union {
    offset: u32,
    userptr: usize,
    fd: i32,
    planes: *mut v4l2_plane,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_plane {
    bytesused: u32,
    length: u32,
    m: v4l2_plane_m_union,
    data_offset: u32,
    reserved: [u32; 11],
}

#[repr(C)]
union v4l2_plane_m_union {
    mem_offset: u32,
    userptr: usize,
    fd: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_timecode {
    type_: u32,
    flags: u32,
    frames: u8,
    seconds: u8,
    minutes: u8,
    hours: u8,
    userbits: [u8; 4],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct timeval {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_streamparm {
    type_: u32,
    parm: v4l2_streamparm_union,
}

#[repr(C)]
union v4l2_streamparm_union {
    capture: v4l2_captureparm,
    output: v4l2_outputparm,
    raw_data: [u8; 200],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_captureparm {
    capability: u32,
    capturemode: u32,
    extendedmode: u32,
    readbuffers: u32,
    timeperframe: v4l2_fract,
    extendedformat: u32,
    io_mode: u32,
    reserved: [u8; 76],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_outputparm {
    capability: u32,
    outputmode: u32,
    extendedmode: u32,
    writebuffers: u32,
    timeperframe: v4l2_fract,
    extendedformat: u32,
    io_mode: u32,
    reserved: [u8; 76],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_fract {
    numerator: u32,
    denominator: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_control {
    id: u32,
    value: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct v4l2_exportbuffer {
    type_: u32,
    index: u32,
    flags: u32,
    fd: i32,
    reserved: [u32; 11],
}

// IOCTL helper macro
macro_rules! ioctl {
    ($fd:expr, $request:expr, $arg:expr) => {
        libc::ioctl($fd, $request as _, $arg)
    };
}

// IOCTL request codes
const VIDIOC_QUERYCAP: u32 = 0x80005600;
const VIDIOC_S_FMT: u32 = 0xc0005605;
const VIDIOC_G_PARM: u32 = 0xc0005615;
const VIDIOC_S_PARM: u32 = 0xc0005616;
const VIDIOC_REQBUFS: u32 = 0xc0005608;
const VIDIOC_QUERYBUF: u32 = 0xc0005609;
const VIDIOC_QBUF: u32 = 0xc000560f;
const VIDIOC_DQBUF: u32 = 0xc0005610;
const VIDIOC_STREAMON: u32 = 0x80005612;
const VIDIOC_STREAMOFF: u32 = 0x80005613;
const VIDIOC_S_CTRL: u32 = 0xc000560c;
const VIDIOC_EXPBUF: u32 = 0x4000560F;
