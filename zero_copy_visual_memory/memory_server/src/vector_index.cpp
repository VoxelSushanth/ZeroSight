/**
 * @file vector_index.cpp
 * @brief Zero-Copy Visual Memory Engine - FAISS Vector Index Implementation
 *
 * Implementation of the VectorIndex class using FAISS for high-performance
 * similarity search with concurrent access patterns.
 *
 * Supports both CPU and GPU FAISS for different performance profiles:
 * - CPU: Standard FAISS indices (FlatL2, IVFPQ, HNSW)
 * - GPU: faiss::gpu indices for sub-millisecond search latency
 */

#include "vector_index.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexReplicas.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>

// GPU FAISS support
#ifdef FAISS_ENABLE_GPU
#include <faiss/gpu/GpuIndex.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/GpuIndexIVF.h>
#include <faiss/gpu/GpuIndexIVFPQ.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/StandardGpuResources.h>
#endif

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <shared_mutex>

namespace visual_memory {

// =============================================================================
// Internal Implementation (PIMPL Pattern)
// =============================================================================

struct VectorIndex::Impl {
    // Configuration
    IndexConfig config;

    // FAISS index (wrapped for thread safety)
    std::unique_ptr<faiss::Index> index;

    // GPU-specific resources (only used when use_gpu = true)
#ifdef FAISS_ENABLE_GPU
    std::unique_ptr<faiss::gpu::StandardGpuResources> gpu_resources;
    faiss::gpu::GpuIndex* gpu_index = nullptr;
#endif

    // Pending vectors queue (for batched insertion)
    std::queue<std::pair<std::vector<float>, int64_t>> pending_vectors;

    // Synchronization primitives
    mutable std::mutex insert_mutex;
    mutable std::shared_mutex search_mutex;
    std::condition_variable indexing_cv;

    // Background indexing thread
    std::thread indexing_thread;
    std::atomic<bool> stop_indexing{false};
    std::atomic<bool> indexing_active{false};

    // Statistics
    std::atomic<size_t> total_vectors{0};
    std::atomic<size_t> pending_count{0};
    mutable std::vector<float> recent_latencies;
    mutable std::mutex latency_mutex;

    // Next auto-assigned ID
    std::atomic<int64_t> next_id{0};

    // Throughput tracking
    std::chrono::steady_clock::time_point last_stats_time;
    size_t last_vector_count = 0;
    float vectors_per_second = 0.0f;

    Impl() : last_stats_time(std::chrono::steady_clock::now()) {}
};

// =============================================================================
// VectorIndex Implementation
// =============================================================================

VectorIndex::VectorIndex(const IndexConfig& config)
    : pimpl_(std::make_unique<Impl>()) {

    pimpl_->config = config;

    // Create FAISS index based on type and GPU preference
    faiss::Index* base_index = nullptr;

#ifdef FAISS_ENABLE_GPU
    // GPU path - use faiss::gpu for sub-millisecond search
    if (config.use_gpu) {
        // Initialize GPU resources
        pimpl_->gpu_resources = std::make_unique<faiss::gpu::StandardGpuResources>();

        if (config.index_type == "FlatL2") {
            pimpl_->gpu_index = new faiss::gpu::GpuIndexFlatL2(
                pimpl_->gpu_resources.get(),
                config.dimension,
                faiss::METRIC_L2
            );
            base_index = pimpl_->gpu_index;
        } else if (config.index_type == "FlatIP") {
            pimpl_->gpu_index = new faiss::gpu::GpuIndexFlatIP(
                pimpl_->gpu_resources.get(),
                config.dimension
            );
            base_index = pimpl_->gpu_index;
        } else if (config.index_type == "IVFPQ") {
            // GPU IVFPQ - requires careful tuning
            pimpl_->gpu_index = new faiss::gpu::GpuIndexIVFPQ(
                pimpl_->gpu_resources.get(),
                config.dimension,
                config.nlist,
                config.m,  // number of sub-quantizers
                config.nbits,  // bits per sub-quantizer
                faiss::METRIC_L2
            );
            base_index = pimpl_->gpu_index;
        } else if (config.index_type == "IVFFlat") {
            pimpl_->gpu_index = new faiss::gpu::GpuIndexIVFFlat(
                pimpl_->gpu_resources.get(),
                config.dimension,
                config.nlist,
                faiss::METRIC_L2
            );
            base_index = pimpl_->gpu_index;
        } else {
            // Fallback to CPU for unsupported GPU indices
            fprintf(stderr, "Warning: GPU not supported for index type %s, using CPU\n",
                    config.index_type.c_str());
        }
    }
#endif

    // CPU path (or fallback)
    if (!base_index) {
        if (config.index_type == "FlatL2") {
            base_index = new faiss::IndexFlatL2(config.dimension);
        } else if (config.index_type == "FlatIP") {
            base_index = new faiss::IndexFlatIP(config.dimension);
        } else if (config.index_type == "IVFPQ") {
            // Create IVF quantizer
            auto* quantizer = new faiss::IndexFlatL2(config.dimension);
            base_index = new faiss::IndexIVFPQ(
                quantizer,
                config.dimension,
                config.nlist,
                config.m,
                config.nbits
            );
        } else if (config.index_type == "IVFFlat") {
            auto* quantizer = new faiss::IndexFlatL2(config.dimension);
            base_index = new faiss::IndexIVFFlat(
                quantizer,
                config.dimension,
                config.nlist,
                faiss::METRIC_L2
            );
        } else if (config.index_type == "HNSW") {
            base_index = new faiss::IndexHNSWFlat(config.dimension, 32);
    } else {
        throw std::runtime_error("Unknown index type: " + config.index_type);
    }
    
    pimpl_->index.reset(base_index);
    
    // Train index if needed (for IVF/PQ indices)
    if (dynamic_cast<faiss::IndexIVF*>(base_index) != nullptr) {
        // Need training data - will train on first batch
        // For now, mark as untrained
    }
    
    // Start background indexing thread
    pimpl_->indexing_thread = std::thread(&VectorIndex::indexing_thread_func, this);
}

VectorIndex::~VectorIndex() {
    pimpl_->stop_indexing = true;
    pimpl_->indexing_cv.notify_all();
    
    if (pimpl_->indexing_thread.joinable()) {
        pimpl_->indexing_thread.join();
    }
}

VectorIndex::VectorIndex(VectorIndex&& other) noexcept 
    : pimpl_(std::move(other.pimpl_)) {}

VectorIndex& VectorIndex::operator=(VectorIndex&& other) noexcept {
    if (this != &other) {
        pimpl_ = std::move(other.pimpl_);
    }
    return *this;
}

int64_t VectorIndex::add(const std::vector<float>& vector, int64_t id) {
    if (vector.size() != static_cast<size_t>(pimpl_->config.dimension)) {
        throw std::runtime_error(
            "Vector dimension mismatch: expected " + 
            std::to_string(pimpl_->config.dimension) + 
            ", got " + std::to_string(vector.size()));
    }
    
    std::lock_guard<std::mutex> lock(pimpl_->insert_mutex);
    
    // Auto-assign ID if not provided
    if (id < 0) {
        id = pimpl_->next_id.fetch_add(1);
    }
    
    // Queue for batch insertion
    pimpl_->pending_vectors.emplace(vector, id);
    pimpl_->pending_count.fetch_add(1);
    
    // Trigger indexing if batch is full
    if (pimpl_->pending_vectors.size() >= pimpl_->config.batch_size) {
        trigger_indexing();
    }
    
    return id;
}

size_t VectorIndex::add_batch(const std::vector<float>& vectors, const std::vector<int64_t>& ids) {
    const size_t num_vectors = vectors.size() / pimpl_->config.dimension;
    
    if (vectors.size() % pimpl_->config.dimension != 0) {
        throw std::runtime_error("Vectors buffer size must be multiple of dimension");
    }
    
    std::lock_guard<std::mutex> lock(pimpl_->insert_mutex);
    
    for (size_t i = 0; i < num_vectors; ++i) {
        std::vector<float> vector(
            vectors.begin() + i * pimpl_->config.dimension,
            vectors.begin() + (i + 1) * pimpl_->config.dimension
        );
        
        int64_t id = (ids.size() > i) ? ids[i] : pimpl_->next_id.fetch_add(1);
        pimpl_->pending_vectors.emplace(std::move(vector), id);
    }
    
    pimpl_->pending_count.fetch_add(num_vectors);
    
    // Trigger indexing if batch is full
    if (pimpl_->pending_vectors.size() >= pimpl_->config.batch_size) {
        trigger_indexing();
    }
    
    return num_vectors;
}

SearchResult VectorIndex::search(const std::vector<float>& query, const SearchParams& params) const {
    if (query.size() != static_cast<size_t>(pimpl_->config.dimension)) {
        throw std::runtime_error("Query dimension mismatch");
    }
    
    if (!is_ready()) {
        return SearchResult{};
    }
    
    std::shared_lock<std::shared_mutex> lock(pimpl_->search_mutex);
    
    SearchResult result;
    result.ids.resize(params.k);
    result.distances.resize(params.k);
    
    auto start = std::chrono::steady_clock::now();
    
    // Set nprobe for IVF indices
    if (auto* ivf_index = dynamic_cast<faiss::IndexIVF*>(pimpl_->index.get())) {
        ivf_index->nprobe = params.nprobe;
    }
    
    // Perform search
    pimpl_->index->search(1, query.data(), params.k, result.distances.data(), result.ids.data());
    
    auto end = std::chrono::steady_clock::now();
    result.latency_us = std::chrono::duration<float, std::micro>(end - start).count();
    
    // Track latency for statistics
    {
        std::lock_guard<std::mutex> lat_lock(pimpl_->latency_mutex);
        pimpl_->recent_latencies.push_back(result.latency_us);
        if (pimpl_->recent_latencies.size() > 100) {
            pimpl_->recent_latencies.erase(pimpl_->recent_latencies.begin());
        }
    }
    
    // Check for exact search
    result.is_exact = dynamic_cast<faiss::IndexFlat*>(pimpl_->index.get()) != nullptr;
    
    return result;
}

std::vector<SearchResult> VectorIndex::search_batch(
    const std::vector<float>& queries, 
    const SearchParams& params) const {
    
    const size_t num_queries = queries.size() / pimpl_->config.dimension;
    std::vector<SearchResult> results(num_queries);
    
    if (!is_ready()) {
        return results;
    }
    
    std::shared_lock<std::shared_mutex> lock(pimpl_->search_mutex);
    
    // Prepare output buffers
    std::vector<int64_t> all_ids(num_queries * params.k);
    std::vector<float> all_distances(num_queries * params.k);
    
    auto start = std::chrono::steady_clock::now();
    
    // Set nprobe for IVF indices
    if (auto* ivf_index = dynamic_cast<faiss::IndexIVF*>(pimpl_->index.get())) {
        ivf_index->nprobe = params.nprobe;
    }
    
    // Batch search
    pimpl_->index->search(
        num_queries, 
        queries.data(), 
        params.k, 
        all_distances.data(), 
        all_ids.data()
    );
    
    auto end = std::chrono::steady_clock::now();
    float total_latency = std::chrono::duration<float, std::micro>(end - start).count();
    
    // Split results
    for (size_t i = 0; i < num_queries; ++i) {
        results[i].ids.assign(
            all_ids.begin() + i * params.k,
            all_ids.begin() + (i + 1) * params.k
        );
        results[i].distances.assign(
            all_distances.begin() + i * params.k,
            all_distances.begin() + (i + 1) * params.k
        );
        results[i].latency_us = total_latency / num_queries;
        results[i].is_exact = dynamic_cast<faiss::IndexFlat*>(pimpl_->index.get()) != nullptr;
    }
    
    // Track latency
    {
        std::lock_guard<std::mutex> lat_lock(pimpl_->latency_mutex);
        pimpl_->recent_latencies.push_back(total_latency / num_queries);
        if (pimpl_->recent_latencies.size() > 100) {
            pimpl_->recent_latencies.erase(pimpl_->recent_latencies.begin());
        }
    }
    
    return results;
}

IndexStats VectorIndex::get_stats() const {
    IndexStats stats;
    
    stats.total_vectors = pimpl_->total_vectors.load();
    stats.pending_vectors = pimpl_->pending_count.load();
    stats.index_type = pimpl_->config.index_type;
    
    // Estimate memory usage
    if (pimpl_->index) {
        stats.memory_usage_bytes = pimpl_->index->ntotal * pimpl_->config.dimension * sizeof(float);
        stats.is_trained = pimpl_->index->is_trained;
    }
    
    // Calculate throughput
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<float>(now - pimpl_->last_stats_time).count();
    if (elapsed > 0.0f) {
        size_t delta = stats.total_vectors - pimpl_->last_vector_count;
        stats.vectors_per_second = delta / elapsed;
        pimpl_->last_vector_count = stats.total_vectors;
        pimpl_->last_stats_time = now;
    }
    
    // Calculate average latency
    {
        std::lock_guard<std::mutex> lock(pimpl_->latency_mutex);
        if (!pimpl_->recent_latencies.empty()) {
            float sum = 0.0f;
            for (float lat : pimpl_->recent_latencies) {
                sum += lat;
            }
            stats.avg_search_latency_us = sum / pimpl_->recent_latencies.size();
        }
    }
    
    return stats;
}

void VectorIndex::flush() {
    std::lock_guard<std::mutex> lock(pimpl_->insert_mutex);
    
    while (!pimpl_->pending_vectors.empty()) {
        trigger_indexing();
    }
    
    // Wait for indexing to complete
    while (pimpl_->indexing_active.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void VectorIndex::clear() {
    std::lock_guard<std::mutex> lock(pimpl_->insert_mutex);
    
    // Clear pending queue
    while (!pimpl_->pending_vectors.empty()) {
        pimpl_->pending_vectors.pop();
    }
    pimpl_->pending_count = 0;
    
    // Reset index
    if (pimpl_->index) {
        pimpl_->index->reset();
    }
    
    pimpl_->total_vectors = 0;
    pimpl_->next_id = 0;
}

void VectorIndex::save(const std::string& filename) const {
    flush();
    
    if (pimpl_->index) {
        faiss::write_index(pimpl_->index.get(), filename.c_str());
    }
}

void VectorIndex::load(const std::string& filename) {
    std::lock_guard<std::mutex> lock(pimpl_->insert_mutex);
    
    pimpl_->index.reset(faiss::read_index(filename.c_str()));
    pimpl_->total_vectors = pimpl_->index->ntotal;
}

bool VectorIndex::is_ready() const {
    return pimpl_->index && pimpl_->index->is_trained && pimpl_->index->ntotal > 0;
}

void VectorIndex::trigger_indexing() {
    pimpl_->indexing_cv.notify_one();
}

void VectorIndex::indexing_thread_func() {
    while (!pimpl_->stop_indexing.load()) {
        // Wait for work
        std::unique_lock<std::mutex> lock(pimpl_->insert_mutex);
        pimpl_->indexing_cv.wait(lock, [this] {
            return !pimpl_->pending_vectors.empty() || pimpl_->stop_indexing.load();
        });
        
        if (pimpl_->stop_indexing.load()) {
            break;
        }
        
        pimpl_->indexing_active = true;
        
        // Collect batch
        std::vector<float> vectors;
        std::vector<int64_t> ids;
        
        while (!pimpl_->pending_vectors.empty() && 
               vectors.size() < pimpl_->config.batch_size * pimpl_->config.dimension) {
            auto& item = pimpl_->pending_vectors.front();
            
            vectors.insert(vectors.end(), item.first.begin(), item.first.end());
            ids.push_back(item.second);
            
            pimpl_->pending_vectors.pop();
            pimpl_->pending_count.fetch_sub(1);
        }
        
        lock.unlock();
        
        // Index the batch
        if (!vectors.empty()) {
            try {
                // Exclusive write lock to prevent concurrent searches during modification
                std::lock_guard<std::shared_mutex> write_lock(pimpl_->search_mutex);
                
                // Train if needed
                if (pimpl_->index && !pimpl_->index->is_trained) {
                    // Use real incoming vectors for training instead of rand() noise.
                    size_t num_train_vectors = vectors.size() / pimpl_->config.dimension;
                    pimpl_->index->train(num_train_vectors, vectors.data());
                }
                
                // Add vectors
                if (pimpl_->index && pimpl_->index->is_trained) {
                    size_t num_add_vectors = vectors.size() / pimpl_->config.dimension;
                    pimpl_->index->add(num_add_vectors, vectors.data(), ids.data());
                    pimpl_->total_vectors.fetch_add(ids.size());
                }
            } catch (const std::exception& e) {
                // Log error but continue
                fprintf(stderr, "Indexing error: %s\n", e.what());
            }
        }
        
        pimpl_->indexing_active = false;
    }
}

} // namespace visual_memory
