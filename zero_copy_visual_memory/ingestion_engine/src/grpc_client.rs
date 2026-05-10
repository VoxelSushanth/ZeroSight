//! Zero-Copy Visual Memory Engine - gRPC Client for VisualMemoryService
//!
//! This module provides a Rust client for the VisualMemoryService defined in
//! memory_engine.proto. It handles:
//! 1. Bidirectional streaming for vector ingestion with backpressure
//! 2. Query requests for similarity search
//! 3. Connection management and reconnection

use anyhow::{Context, Result};
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{mpsc, RwLock};
use tokio_stream::{Stream, StreamExt};
use tonic::{
    transport::{Channel, Endpoint},
    Request, Response, Status,
};
use tracing::{debug, error, info, warn};

use memory_engine_proto::visual_memory_service_client::VisualMemoryServiceClient;
use memory_engine_proto::{
    Acknowledgment, ControlMessage, IndexStats, QueryRequest, QueryResponse, VectorStream,
};

mod memory_engine_proto {
    include!(concat!(env!("OUT_DIR"), "/memory_engine_proto.rs"));
}

pub type VectorStreamSink = mpsc::Sender<Result<VectorStream, Status>>;
pub type AcknowledgmentStream = Pin<Box<dyn Stream<Item = Result<Acknowledgment, Status>> + Send>>;

#[derive(Debug, Clone)]
pub struct GrpcClientConfig {
    pub server_address: String,
    pub max_concurrent_requests: usize,
    pub connection_timeout_ms: u64,
    pub request_timeout_ms: u64,
}

impl Default for GrpcClientConfig {
    fn default() -> Self {
        Self {
            server_address: "http://localhost:50051".to_string(),
            max_concurrent_requests: 100,
            connection_timeout_ms: 5000,
            request_timeout_ms: 30000,
        }
    }
}

pub struct VisualMemoryClient {
    client: VisualMemoryServiceClient<Channel>,
    config: GrpcClientConfig,
}

impl VisualMemoryClient {
    pub async fn connect(config: GrpcClientConfig) -> Result<Self> {
        info!("Connecting to VisualMemoryService at {}", config.server_address);

        let endpoint = Endpoint::from_shared(config.server_address.clone())
            .context("Invalid server address")?
            .connect_timeout(std::time::Duration::from_millis(config.connection_timeout_ms))
            .timeout(std::time::Duration::from_millis(config.request_timeout_ms));

        let channel = endpoint.connect().await.context("Failed to connect to server")?;

        let client = VisualMemoryServiceClient::new(channel);

        info!("Successfully connected to VisualMemoryService");

        Ok(Self { client, config })
    }

    pub async fn stream_vectors(
        &mut self,
        mut input: mpsc::Receiver<VectorStream>,
    ) -> Result<AcknowledgmentStream> {
        debug!("Starting bidirectional vector streaming");

        let (tx, rx) = mpsc::channel(100);

        let request = Request::new(tokio_stream::wrappers::ReceiverStream::new(rx));

        let response: Response<AcknowledgmentStream> = self
            .client
            .stream_vectors(request)
            .await
            .context("Failed to start vector streaming")?;

        let ack_stream = response.into_inner();

        let output_stream = async_stream::stream! {
            let mut input = input;
            while let Some(item) = input.recv().await {
                yield Ok(item);
            }
        };

        tokio::spawn(async move {
            let mut sink = tx;
            let mut stream = Box::pin(output_stream) while let Some(item) = stream.next().await {
                if let Err(e) = sink.send(item).await {
                    error!("Failed to send vector to server: {}", e);
                    break;
                }
            }
        });

        Ok(Box::pin(ack_stream))
    }

    pub async fn query(&mut self, request: QueryRequest) -> Result<QueryResponse> {
        debug!("Sending query request with ID: {}", request.query_id);

        let response = self
            .client
            .query(request)
            .await
            .context("Query request failed")?
            .into_inner();

        debug!(
            "Query completed in {}μs, found {} neighbors",
            response.search_latency_us,
            response.neighbor_ids.len()
        );

        Ok(response)
    }

    pub async fn control(
        &mut self,
        messages: mpsc::Receiver<ControlMessage>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<IndexStats, Status>> + Send>>>
    {
        debug!("Starting control stream");

        let (tx, rx) = mpsc::channel(100);

        let request = Request::new(tokio_stream::wrappers::ReceiverStream::new(rx));

        let response = self
            .client
            .control(request)
            .await
            .context("Failed to start control stream")?
            .into_inner();

        tokio::spawn(async move {
            let mut messages = messages;
            let mut sink = tx;
            while let Some(msg) = messages.recv().await {
                if sink.send(msg).await.is_err() {
                    break;
                }
            }
        });

        Ok(Box::pin(response))
    }
}

pub struct ClientPool {
    clients: Arc<RwLock<Vec<VisualMemoryClient>>>,
    config: GrpcClientConfig,
}

impl ClientPool {
    pub async fn new(config: GrpcClientConfig, pool_size: usize) -> Result<Self> {
        let mut clients = Vec::with_capacity(pool_size);

        for _ in 0..pool_size {
            match VisualMemoryClient::connect(config.clone()).await {
                Ok(client) => clients.push(client),
                Err(e) => {
                    warn!("Failed to create client in pool: {}", e);
                }
            }
        }

        if clients.is_empty() {
            anyhow::bail!("Failed to create any clients in the pool");
        }

        info!("Created client pool with {} clients", clients.len());

        Ok(Self {
            clients: Arc::new(RwLock::new(clients)),
            config,
        })
    }

    pub async fn get_client(&self) -> Option<VisualMemoryClient> {
        let clients = self.clients.read().await;
        clients.first().cloned()
    }

    pub async fn return_client(&self, client: VisualMemoryClient) {
        let mut clients = self.clients.write().await;
        clients.push(client);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_client_config_defaults() {
        let config = GrpcClientConfig::default();
        assert_eq!(config.server_address, "http://localhost:50051");
        assert_eq!(config.max_concurrent_requests, 100);
    }
}
