// src/tokenizer.h
// TokenBurst — High-performance O(N log N) C++17 BPE tokenizer interface.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vocab.h"

namespace tokenburst {

struct BenchmarkResult {
    size_t total_bytes = 0;
    size_t total_tokens = 0;
    size_t documents = 0;
    size_t threads = 1;
    double elapsed_ms = 0.0;
    double throughput_mb_per_sec = 0.0;
    double tokens_per_sec = 0.0;
    double compression_ratio = 0.0;
    bool roundtrip_ok = false;
};

class Tokenizer {
public:
    Tokenizer() = default;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) = delete;
    Tokenizer& operator=(Tokenizer&&) = delete;

    // Load vocab.json and derive BPE merge ranks from token IDs.
    bool load(const std::string& vocab_path);

    // Load vocab.json plus an explicit GPT-2 / HuggingFace merges.txt table.
    bool load(const std::string& vocab_path, const std::string& merges_path);

    // Encode a single text into token IDs in O(N log N) time with zero per-pair allocations.
    std::vector<int64_t> encode(std::string_view text) const;

    // Encode a batch of documents in parallel across `num_threads` (0 = hardware_concurrency).
    std::vector<std::vector<int64_t>> encode_batch(
        const std::vector<std::string>& texts,
        size_t num_threads = 0) const;

    // Decode token IDs back into text.
    std::string decode(const std::vector<int64_t>& tokens) const;

    // Run a reproducible throughput + round-trip benchmark over synthetic documents.
    BenchmarkResult benchmark(
        std::string_view seed_text,
        size_t target_bytes,
        size_t num_threads = 0) const;

    // Access vocab.
    const Vocab& vocab() const { return vocab_; }

    // Number of active BPE merge rules.
    size_t merge_count() const {
        return explicit_merges_ ? pair_merges_.size() : merge_rank_view_.size();
    }

private:
    struct PairRule {
        int64_t rank = 0;
        int64_t merged_id = -1;
    };

    void rebuild_vocab_views();

    Vocab vocab_;
    // Owns contiguous string storage backing all std::string_view keys below.
    std::vector<std::string> key_storage_;
    std::unordered_map<std::string_view, int64_t> token_id_view_;
    std::unordered_map<std::string_view, int64_t> merge_rank_view_;

    // Explicit merges.txt table keyed by (uint64_t(left_id) << 32) | uint64_t(right_id).
    bool explicit_merges_ = false;
    std::unordered_map<uint64_t, PairRule> pair_merges_;
};

}  // namespace tokenburst
