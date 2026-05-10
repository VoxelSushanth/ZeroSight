//! Zero-Copy Visual Memory Engine - Ingestion Engine Main Entry Point
//!
//! This module orchestrates the real-time video processing pipeline:
//! 1. Captures frames via V4L2 with zero-copy memory mapping
//! 2. Maps camera buffers directly to GPU memory (DMABUF/pinned)
//! 3. Invokes CUDA feature extraction kernels via FFI
//! 4. Streams feature vectors to the FAISS memory server via gRPC
//!
//! Performance Goals:
//! - Sub-millisecond end-to-end latency
//! - Zero frame drops at 60 FPS
//! - CPU bypass during ingestion and compute

#![warn(clippy::all, clippy::pedantic)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::module_name_repetitions)]

mod camera_v4l2;
mod ffi;
mod grpc_client;

use anyhow::{Context, Result};
use std::sync::Arc;
use tokio::sync::{mpsc, RwLock};
use tracing::{debug, error, info, warn};

use crate::camera_v4l2::{CameraConfig, V4L2Capture};
use crate::ffi::{CudaMemoryManager, FeatureExtractor};
use crate::grpc_client::{GrpcClientConfig, VisualMemoryClient};

mod memory_engine_proto {
    include!(concat!(env!("OUT_DIR"), "/memory_engine_proto.rs"));
}

/// Pipeline configuration
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Camera device path (e.g., "/dev/video0")
    pub camera_device: String,
    
    /// Frame width in pixels
    pub width: u32,
    
    /// Frame height in pixels
    pub height: u32,
    
    /// Frames per second target
    pub fps: u32,
    
    /// Feature vector dimension
    pub feature_dim: u32,
    
    /// Whether to normalize output vectors
    pub normalize: bool,
    
    /// gRPC server address for memory server
    pub memory_server_addr: String,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            camera_device: "/dev/video0".to_string(),
            width: 1920,
            height: 1080,
            fps: 60,
            feature_dim: 256,
            normalize: true,
            memory_server_addr: "http://localhost:50051".to_string(),
        }
    }
}

/// Main pipeline orchestrator
pub struct VisualMemoryPipeline {
    config: PipelineConfig,
    camera: V4L2Capture,
    feature_extractor: FeatureExtractor,
    cuda_memory_manager: CudaMemoryManager,
    grpc_client: Option<VisualMemoryClient>,
    running: bool,
}

impl VisualMemoryPipeline {
    /// Create a new pipeline instance
    pub fn new(config: PipelineConfig) -> Result<Self> {
        info!("Initializing Visual Memory Pipeline");
        info!("Camera: {} @ {}x{} {}fps", 
              config.camera_device, config.width, config.height, config.fps);
        info!("Feature dimension: {}", config.feature_dim);
        
        // Initialize V4L2 capture with zero-copy buffers
        let camera_config = CameraConfig {
            device: config.camera_device.clone(),
            width: config.width,
            height: config.height,
            fps: config.fps,
            use_dmabuf: true,  // Enable zero-copy DMABUF
        };
        
        let camera = V4L2Capture::new(&camera_config)
            .context("Failed to initialize V4L2 capture")?;

        // Initialize CUDA memory manager for DMABUF importing
        let cuda_memory_manager = CudaMemoryManager::new()
            .context("Failed to initialize CUDA memory manager")?;

        // Initialize CUDA feature extractor
        let feature_extractor = FeatureExtractor::new(
            config.width,
            config.height,
            3,  // RGB channels
            config.feature_dim,
            config.normalize,
        ).context("Failed to initialize feature extractor")?;

        // Initialize gRPC client (will be connected in run_async)
        let grpc_client = None;

        Ok(Self {
            config,
            camera,
            feature_extractor,
            cuda_memory_manager,
            grpc_client,
            running: false,
        })
    }

    /// Initialize gRPC connection (must be called before run)
    pub async fn connect_grpc(&mut self) -> Result<()> {
        info!("Connecting to memory server at {}", self.config.memory_server_addr);
        let config = GrpcClientConfig {
            server_address: self.config.memory_server_addr.clone(),
            ..Default::default()
        };
        self.grpc_client = Some(VisualMemoryClient::connect(config).await?);
        Ok(())
    }
    
    /// Run the main processing loop
    pub async fn run(&mut self) -> Result<()> {
        info!("Starting pipeline main loop");
        self.running = true;
        
        let mut frame_count: u64 = 0;
        let start_time = std::time::Instant::now();
        
        // Setup streaming if gRPC client is available
        let mut stream_tx = None;
        if let Some(ref mut client) = self.grpc_client {
            let (tx, rx) = tokio::sync::mpsc::channel(100);
            match client.stream_vectors(rx).await {
                Ok(mut _ack_stream) => {
                    info!("Successfully started bidirectional gRPC stream");
                    stream_tx = Some(tx);
                    
                    // In a real app we'd spawn a task to process _ack_stream
                    // tokio::spawn(async move {
                    //     while let Some(ack) = _ack_stream.next().await { ... }
                    // });
                }
                Err(e) => {
                    error!("Failed to start gRPC stream: {}", e);
                }
            }
        }

        while self.running {
            // Capture frame (zero-copy via DMABUF)
            let frame = match self.camera.capture_frame_dmabuf().await {
                Ok(f) => f,
                Err(e) => {
                    warn!("Frame capture error: {}", e);
                    continue;
                }
            };
            
            frame_count += 1;
            
            // Map DMABUF to GPU memory
            let gpu_memory = match self.cuda_memory_manager.import_dmabuf(frame.dmabuf_fd, frame.buffer_len as u64) {
                Ok(mem) => mem,
                Err(e) => {
                    error!("Failed to import DMABUF: {}", e);
                    let _ = self.camera.return_buffer(frame);
                    continue;
                }
            };
            
            // Extract features on GPU using ZERO-COPY path
            let features = match unsafe { self.feature_extractor.extract_from_gpu_memory(&gpu_memory, self.config.feature_dim).await } {
                Ok(f) => f,
                Err(e) => {
                    error!("Feature extraction error: {}", e);
                    let _ = self.camera.return_buffer(frame);
                    continue;
                }
            };

            // Send to gRPC stream (memory server)
            if let Some(tx) = &stream_tx {
                let mut metadata = memory_engine_proto::VectorMetadata::default();
                if let Ok(metrics) = self.feature_extractor.get_metrics() {
                    metadata.gpu_latency_us = metrics.kernel_time_us as u32;
                    metadata.mem_transfer_us = 0; // True zero-copy
                }

                let vector_stream = memory_engine_proto::VectorStream {
                    frame_id: frame.frame_id,
                    timestamp_ns: frame.timestamp_ns,
                    vector_dimension: self.config.feature_dim,
                    feature_vector: features.into(),
                    metadata: Some(metadata),
                };

                if let Err(e) = tx.send(vector_stream).await {
                    error!("Failed to queue vector for streaming: {}", e);
                }
            }
            
            // Return buffer to camera
            if let Err(e) = self.camera.return_buffer(frame) {
                error!("Failed to return buffer to camera: {}", e);
            }
            
            // Log progress every 100 frames
            if frame_count % 100 == 0 {
                let elapsed = start_time.elapsed().as_secs_f64();
                let actual_fps = frame_count as f64 / elapsed;
                info!("Processed {} frames ({:.1} FPS)", frame_count, actual_fps);
                
                // Log GPU metrics
                if let Ok(metrics) = self.feature_extractor.get_metrics() {
                    info!("GPU kernel time: {:.2} μs, Throughput: {:.2} GB/s", 
                          metrics.kernel_time_us, metrics.throughput_gbps);
                }
            }
        }
        
        info!("Pipeline stopped after {} frames", frame_count);
        Ok(())
    }
    
    /// Stop the pipeline
    pub fn stop(&mut self) {
        info!("Stopping pipeline...");
        self.running = false;
    }
    
    /// Get pipeline statistics
    pub fn get_stats(&self) -> PipelineStats {
        PipelineStats {
            frames_captured: self.camera.frame_count(),
            gpu_kernel_time_us: self.feature_extractor.last_kernel_time_us().unwrap_or(0.0),
            gpu_throughput_gbps: self.feature_extractor.last_throughput_gbps().unwrap_or(0.0),
        }
    }
}

/// Pipeline statistics
#[derive(Debug, Clone)]
pub struct PipelineStats {
    pub frames_captured: u64,
    pub gpu_kernel_time_us: f32,
    pub gpu_throughput_gbps: f32,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("ingestion_engine=info".parse().unwrap())
                .add_directive("v4l=warn".parse().unwrap()),
        )
        .json()
        .init();
    
    info!("Zero-Copy Visual Memory Engine - Ingestion Engine");
    info!("=================================================");
    
    // Load configuration from environment or use defaults
    let config = PipelineConfig {
        camera_device: std::env::var("CAMERA_DEVICE")
            .unwrap_or_else(|_| "/dev/video0".to_string()),
        width: std::env::var("FRAME_WIDTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1920),
        height: std::env::var("FRAME_HEIGHT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1080),
        fps: std::env::var("FPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60),
        feature_dim: std::env::var("FEATURE_DIM")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256),
        normalize: std::env::var("NORMALIZE")
            .ok()
            .map(|s| s == "true" || s == "1")
            .unwrap_or(true),
        memory_server_addr: std::env::var("MEMORY_SERVER_ADDR")
            .unwrap_or_else(|_| "http://localhost:50051".to_string()),
    };
    
    // Create and run pipeline
    let mut pipeline = VisualMemoryPipeline::new(config)?;

    // Connect to memory server
    if let Err(e) = pipeline.connect_grpc().await {
        warn!("Failed to connect to memory server: {}. Continuing without gRPC.", e);
    }

    // Handle shutdown signals
    tokio::select! {
        result = pipeline.run() => {
            if let Err(e) = result {
                error!("Pipeline error: {}", e);
                return Err(e);
            }
        }
        _ = tokio::signal::ctrl_c() => {
            info!("Received shutdown signal");
            pipeline.stop();
        }
    }
    
    // Print final statistics
    let stats = pipeline.get_stats();
    info!("Final Statistics:");
    info!("  Frames captured: {}", stats.frames_captured);
    info!("  Avg GPU kernel time: {:.2} μs", stats.gpu_kernel_time_us);
    info!("  Avg GPU throughput: {:.2} GB/s", stats.gpu_throughput_gbps);
    
    Ok(())
}
