/**
 * @file main.cpp
 * @brief Zero-Copy Visual Memory Engine - gRPC Memory Server Entry Point
 * 
 * This is the main entry point for the FAISS-based vector memory server.
 * It provides:
 * - gRPC service for streaming vector ingestion
 * - Similarity search queries
 * - Index management and statistics
 * 
 * The server is designed for high-throughput, low-latency operation with
 * concurrent clients (multiple ingestion engines).
 */

#include <iostream>
#include <string>
#include <memory>
#include <thread>
#include <atomic>
#include <chrono>
#include <csignal>

#include <grpcpp/grpcpp.h>
#include <google/protobuf/timestamp.pb.h>

#include "vector_index.h"
#include "memory_engine.grpc.pb.h"

using grpc::Server;
using grpc::ServerBuilder;
using grpc::ServerContext;
using grpc::ServerReaderWriter;
using grpc::Status;
using grpc::StatusCode;

using memory_engine::VisualMemoryService;
using memory_engine::VectorStream;
using memory_engine::Acknowledgment;
using memory_engine::AckStatus;
using memory_engine::QueryRequest;
using memory_engine::QueryResponse;
using memory_engine::ControlMessage;
using memory_engine::IndexStats;

namespace visual_memory {

/**
 * @brief gRPC service implementation for Visual Memory Engine
 */
class VisualMemoryServiceImpl final : public VisualMemoryService::Service {
public:
    explicit VisualMemoryServiceImpl(const IndexConfig& config)
        : index_(config), query_counter_(0) {}
    
    /**
     * @brief Stream vectors from ingestion engine to memory server
     * 
     * Bidirectional streaming allows:
     * - Backpressure control via acknowledgment queue depth
     * - Real-time status updates
     * - Efficient batching of inserts
     */
    Status StreamVectors(
        ServerContext* context,
        ServerReaderWriter<Acknowledgment, VectorStream>* stream) override {
        
        std::vector<float> batch_vectors;
        std::vector<int64_t> batch_ids;
        const size_t max_batch_size = 100;
        
        VectorStream request;
        while (stream->Read(&request)) {
            // Parse feature vector from bytes
            const auto& vec_bytes = request.feature_vector();
            const size_t num_floats = vec_bytes.size() / sizeof(float);
            
            if (num_floats != static_cast<size_t>(request.vector_dimension())) {
                // Send error acknowledgment
                Acknowledgment ack;
                ack.set_frame_id(request.frame_id());
                ack.set_status(AckStatus::ACK_ERROR);
                ack.set_error_message("Vector dimension mismatch");
                stream->Write(ack);
                continue;
            }
            
            // Add to batch
            batch_vectors.insert(
                batch_vectors.end(),
                reinterpret_cast<const float*>(vec_bytes.data()),
                reinterpret_cast<const float*>(vec_bytes.data()) + num_floats
            );
            batch_ids.push_back(request.frame_id());
            
            // Process batch when full
            if (batch_vectors.size() >= max_batch_size * request.vector_dimension()) {
                index_.add_batch(batch_vectors, batch_ids);
                batch_vectors.clear();
                batch_ids.clear();
            }
            
            // Send acknowledgment
            Acknowledgment ack;
            ack.set_frame_id(request.frame_id());
            ack.set_status(AckStatus::ACK_QUEUED);
            
            // Estimate queue depth
            auto stats = index_.get_stats();
            ack.set_queue_depth(static_cast<uint32_t>(stats.pending_vectors));
            
            stream->Write(ack);
        }
        
        // Flush remaining batch
        if (!batch_vectors.empty()) {
            index_.add_batch(batch_vectors, batch_ids);
        }
        
        return Status::OK;
    }
    
    /**
     * @brief Perform similarity search query
     * 
     * Unary RPC for single query requests.
     * Returns top-k nearest neighbors with distances.
     */
    Status Query(
        ServerContext* context,
        const QueryRequest* request,
        QueryResponse* response) override {
        
        auto start = std::chrono::steady_clock::now();
        
        // Parse query vector
        const auto& vec_bytes = request->query_vector();
        const size_t num_floats = vec_bytes.size() / sizeof(float);
        
        if (num_floats != static_cast<size_t>(request->vector_dimension())) {
            return Status(StatusCode::INVALID_ARGUMENT, "Vector dimension mismatch");
        }
        
        std::vector<float> query(
            reinterpret_cast<const float*>(vec_bytes.data()),
            reinterpret_cast<const float*>(vec_bytes.data()) + num_floats
        );
        
        // Build search parameters
        SearchParams params;
        params.k = request->top_k();
        params.nprobe = request->search_params().nprobe();
        params.enable_exact_fallback = request->search_params().enable_exact_fallback();
        
        if (request->max_latency_us() > 0) {
            params.max_latency_us = request->max_latency_us();
        }
        
        // Perform search
        SearchResult result = index_.search(query, params);
        
        auto end = std::chrono::steady_clock::now();
        auto latency = std::chrono::duration<double, std::micro>(end - start).count();
        
        // Build response
        response->set_query_id(query_counter_.fetch_add(1));
        response->set_search_latency_us(static_cast<uint32_t>(latency));
        response->set_is_exact_search(result.is_exact);
        
        for (size_t i = 0; i < result.ids.size() && i < request->top_k(); ++i) {
            response->add_neighbor_ids(result.ids[i]);
            response->add_distances(result.distances[i]);
        }
        
        return Status::OK;
    }
    
    /**
     * @brief Control stream for index management
     * 
     * Handles commands like:
     * - Start/stop indexing
     * - Clear index
     * - Get statistics
     */
    Status Control(
        ServerContext* context,
        ServerReaderWriter<IndexStats, ControlMessage>* stream) override {
        
        ControlMessage request;
        while (stream->Read(&request)) {
            IndexStats response_stats;
            
            switch (request.command_case()) {
                case ControlMessage::kStartIndexing: {
                    const auto& start_cmd = request.start_indexing();
                    std::cout << "Starting indexing: type=" << start_cmd.index_type() 
                              << ", capacity=" << start_cmd.initial_capacity() << std::endl;
                    break;
                }
                
                case ControlMessage::kStopIndexing: {
                    const auto& stop_cmd = request.stop_indexing();
                    std::cout << "Stopping indexing: " << stop_cmd.reason() << std::endl;
                    index_.flush();
                    break;
                }
                
                case ControlMessage::kClearIndex: {
                    const auto& clear_cmd = request.clear_index();
                    if (clear_cmd.confirm()) {
                        std::cout << "Clearing index..." << std::endl;
                        index_.clear();
                    }
                    break;
                }
                
                case ControlMessage::kGetStats: {
                    const auto& stats_cmd = request.get_stats();
                    (void)stats_cmd;  // Use detailed flag if needed
                    
                    auto stats = index_.get_stats();
                    
                    response_stats.set_total_vectors(stats.total_vectors);
                    response_stats.set_index_type(stats.index_type);
                    response_stats.set_memory_usage_bytes(stats.memory_usage_bytes);
                    response_stats.set_vectors_per_second(static_cast<uint32_t>(stats.vectors_per_second));
                    response_stats.set_avg_search_latency_us(stats.avg_search_latency_us);
                    
                    stream->Write(response_stats);
                    break;
                }
                
                default:
                    break;
            }
        }
        
        return Status::OK;
    }
    
private:
    VectorIndex index_;
    std::atomic<uint64_t> query_counter_{0};
};

} // namespace visual_memory

// =============================================================================
// Global State and Signal Handling
// =============================================================================

namespace {
    std::atomic<bool> g_shutdown_requested{false};
    Server* g_server = nullptr;
}

void signal_handler(int signum) {
    std::cout << "\nReceived signal " << signum << ", shutting down..." << std::endl;
    g_shutdown_requested = true;
    
    if (g_server) {
        g_server->Shutdown();
    }
}

// =============================================================================
// Main Entry Point
// =============================================================================

int main(int argc, char** argv) {
    using namespace visual_memory;
    
    // Parse command line arguments
    std::string server_address = "0.0.0.0:50051";
    int feature_dim = 256;
    std::string index_type = "IVFPQ";
    int nlist = 256;
    int m = 8;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--address" && i + 1 < argc) {
            server_address = argv[++i];
        } else if (arg == "--dim" && i + 1 < argc) {
            feature_dim = std::stoi(argv[++i]);
        } else if (arg == "--index-type" && i + 1 < argc) {
            index_type = argv[++i];
        } else if (arg == "--nlist" && i + 1 < argc) {
            nlist = std::stoi(argv[++i]);
        } else if (arg == "--m" && i + 1 < argc) {
            m = std::stoi(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --address ADDR    Server address (default: 0.0.0.0:50051)\n"
                      << "  --dim N           Feature dimension (default: 256)\n"
                      << "  --index-type TYPE Index type: FlatL2, IVFPQ, HNSW (default: IVFPQ)\n"
                      << "  --nlist N         IVF clusters (default: 256)\n"
                      << "  --m N             PQ sub-quantizers (default: 8)\n"
                      << "  --help, -h        Show this help\n";
            return 0;
        }
    }
    
    // Setup signal handlers
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    
    std::cout << "=================================================\n";
    std::cout << "Zero-Copy Visual Memory Engine - Memory Server\n";
    std::cout << "=================================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Address:       " << server_address << "\n";
    std::cout << "  Feature dim:   " << feature_dim << "\n";
    std::cout << "  Index type:    " << index_type << "\n";
    std::cout << "  IVF clusters:  " << nlist << "\n";
    std::cout << "  PQ sub-quant:  " << m << "\n";
    std::cout << "=================================================\n";
    
    // Configure index
    IndexConfig config;
    config.dimension = feature_dim;
    config.index_type = index_type;
    config.nlist = nlist;
    config.m = m;
    config.batch_size = 1000;
    config.use_gpu = false;  // Enable based on availability
    
    // Create and start server
    VisualMemoryServiceImpl service(config);
    
    ServerBuilder builder;
    builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    
    // Optimize gRPC settings for low latency
    builder.SetMaxReceiveMessageSize(64 * 1024 * 1024);  // 64 MB
    builder.SetMaxSendMessageSize(64 * 1024 * 1024);
    
    // Compression for network efficiency
    builder.SetDefaultCompressionAlgorithm(GRPC_COMPRESS_GZIP);
    
    std::unique_ptr<Server> server(builder.BuildAndStart());
    
    if (!server) {
        std::cerr << "Failed to start server. Is port " << server_address << " in use?\n";
        return 1;
    }
    
    g_server = server.get();
    
    std::cout << "Server listening on " << server_address << "\n";
    std::cout << "Waiting for connections...\n\n";
    
    // Wait for shutdown signal
    while (!g_shutdown_requested.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    
    std::cout << "Shutting down gracefully...\n";
    server->Shutdown();
    g_server = nullptr;
    
    std::cout << "Server stopped.\n";
    return 0;
}
