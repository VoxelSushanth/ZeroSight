/**
 * @file vector_index.h
 * @brief Zero-Copy Visual Memory Engine - FAISS Vector Index Wrapper
 * 
 * This header defines the interface for high-performance vector indexing
 * using FAISS with support for concurrent inserts and searches.
 * 
 * Key Features:
 * - Thread-safe concurrent inserts
 * - Non-blocking background indexing
 * - Multiple index types (FlatL2, IVFPQ, HNSW)
 * - Configurable search parameters
 */

#pragma once

#include <vector>
#include <memory>
#include <string>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <queue>
#include <functional>

namespace visual_memory {

/**
 * @brief Configuration for vector index
 */
struct IndexConfig {
    /// Dimension of vectors
    int dimension = 256;
    
    /// Index type: "FlatL2", "IVFPQ", "HNSW"
    std::string index_type = "IVFPQ";
    
    /// For IVF: number of clusters
    int nlist = 256;
    
    /// For PQ: number of sub-quantizers
    int m = 8;
    
    /// For PQ: bits per code
    int nbits = 8;
    
    /// Maximum vectors before triggering background indexing
    size_t batch_size = 1000;
    
    /// Enable GPU acceleration (if available)
    bool use_gpu = false;
    
    /// GPU device ID
    int gpu_id = 0;
};

/**
 * @brief Search result structure
 */
struct SearchResult {
    /// IDs of nearest neighbors
    std::vector<int64_t> ids;
    
    /// Distances to nearest neighbors
    std::vector<float> distances;
    
    /// Search time in microseconds
    float latency_us = 0.0f;
    
    /// Whether exact search was used
    bool is_exact = false;
};

/**
 * @brief Search parameters
 */
struct SearchParams {
    /// Number of clusters to visit (for IVF)
    int nprobe = 10;
    
    /// Number of nearest neighbors to return
    int k = 5;
    
    /// Enable exact search fallback
    bool enable_exact_fallback = true;
    
    /// Maximum acceptable latency in microseconds (0 = no limit)
    int max_latency_us = 0;
};

/**
 * @brief Statistics about the index
 */
struct IndexStats {
    /// Total number of vectors
    size_t total_vectors = 0;
    
    /// Vectors pending indexing
    size_t pending_vectors = 0;
    
    /// Index memory usage in bytes
    size_t memory_usage_bytes = 0;
    
    /// Vectors indexed per second
    float vectors_per_second = 0.0f;
    
    /// Average search latency over last N queries
    float avg_search_latency_us = 0.0f;
    
    /// Index type
    std::string index_type;
    
    /// Is index trained
    bool is_trained = false;
};

/**
 * @brief FAISS vector index wrapper with concurrent access
 * 
 * This class provides a thread-safe wrapper around FAISS indices with:
 * - Lock-free reads for search operations
 * - Batched async writes for insert operations
 * - Background indexing to minimize search latency impact
 */
class VectorIndex {
public:
    /**
     * @brief Construct a new Vector Index
     * 
     * @param config Index configuration
     */
    explicit VectorIndex(const IndexConfig& config);
    
    /**
     * @brief Destructor - waits for background threads to complete
     */
    ~VectorIndex();
    
    // Non-copyable, movable
    VectorIndex(const VectorIndex&) = delete;
    VectorIndex& operator=(const VectorIndex&) = delete;
    VectorIndex(VectorIndex&& other) noexcept;
    VectorIndex& operator=(VectorIndex&& other) noexcept;
    
    /**
     * @brief Add a vector to the index (async, batched)
     * 
     * Vector is queued for batch insertion. Returns immediately.
     * 
     * @param vector Vector data (must match configured dimension)
     * @param id Optional vector ID (auto-assigned if -1)
     * @return Assigned vector ID
     */
    int64_t add(const std::vector<float>& vector, int64_t id = -1);
    
    /**
     * @brief Add multiple vectors (async, batched)
     * 
     * @param vectors Vector data (flattened: n * dimension)
     * @param ids Optional vector IDs (auto-assigned if empty)
     * @return Number of vectors added
     */
    size_t add_batch(const std::vector<float>& vectors, const std::vector<int64_t>& ids = {});
    
    /**
     * @brief Search for nearest neighbors
     * 
     * Thread-safe, non-blocking read operation.
     * 
     * @param query Query vector
     * @param params Search parameters
     * @return Search results
     */
    SearchResult search(const std::vector<float>& query, const SearchParams& params = {}) const;
    
    /**
     * @brief Search for multiple queries
     * 
     * @param queries Query vectors (flattened: n * dimension)
     * @param params Search parameters
     * @return Search results for each query
     */
    std::vector<SearchResult> search_batch(
        const std::vector<float>& queries, 
        const SearchParams& params = {}) const;
    
    /**
     * @brief Get current index statistics
     */
    IndexStats get_stats() const;
    
    /**
     * @brief Force immediate indexing of pending vectors
     * 
     * Blocks until all pending vectors are indexed.
     */
    void flush();
    
    /**
     * @brief Clear the entire index
     */
    void clear();
    
    /**
     * @brief Save index to disk
     * 
     * @param filename Output file path
     */
    void save(const std::string& filename) const;
    
    /**
     * @brief Load index from disk
     * 
     * @param filename Input file path
     */
    void load(const std::string& filename);
    
    /**
     * @brief Check if index is ready for searching
     */
    bool is_ready() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
    
    /**
     * @brief Background indexing thread function
     */
    void indexing_thread_func();
    
    /**
     * @brief Trigger background indexing
     */
    void trigger_indexing();
};

} // namespace visual_memory
