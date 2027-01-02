// src/tokenizer.cpp
// TokenBurst — High-performance O(N log N) linked-list + min-heap BPE tokenizer.

#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <thread>
#include <utility>

namespace tokenburst {

namespace {

constexpr size_t kNoIndex = std::numeric_limits<size_t>::max();

bool is_utf8_cont(unsigned char b) {
    return (b & 0xC0u) == 0x80u;
}

uint64_t pack_pair_key(int64_t left_id, int64_t right_id) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(right_id));
}

struct SpanNode {
    size_t start = 0;
    size_t len = 0;
    int64_t token_id = -1;
    size_t prev = kNoIndex;
    size_t next = kNoIndex;
    uint32_t version = 0;
    bool alive = true;
};

struct MergeCandidate {
    int64_t rank = 0;
    size_t left = 0;
    size_t right = 0;
    int64_t merged_id = -1;
    uint32_t left_ver = 0;
    uint32_t right_ver = 0;

    // Min-heap comparator: smallest rank first, then leftmost index for exact BPE determinism.
    bool operator>(const MergeCandidate& other) const {
        if (rank != other.rank) {
            return rank > other.rank;
        }
        return left > other.left;
    }
};

std::vector<SpanNode> split_utf8_spans(std::string_view text) {
    std::vector<SpanNode> nodes;
    nodes.reserve(text.size());

    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;

        if (c < 0x80u) {
            len = 1;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 2 <= n &&
                is_utf8_cont(static_cast<unsigned char>(text[i + 1]))) {
                len = 2;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 3 <= n) {
                const unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
                const bool valid_b1 =
                    (c == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                  : (c == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                 : is_utf8_cont(b1);
                if (valid_b1 && is_utf8_cont(b2)) {
                    len = 3;
                }
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 4 <= n) {
                const unsigned char b1 = static_cast<unsigned char>(text[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(text[i + 2]);
                const unsigned char b3 = static_cast<unsigned char>(text[i + 3]);
                const bool valid_b1 =
                    (c == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                  : (c == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                 : is_utf8_cont(b1);
                if (valid_b1 && is_utf8_cont(b2) && is_utf8_cont(b3)) {
                    len = 4;
                }
            }
        }

        const size_t idx = nodes.size();
        SpanNode node;
        node.start = i;
        node.len = len;
        node.prev = (idx == 0) ? kNoIndex : (idx - 1);
        node.next = kNoIndex;
        if (idx > 0) {
            nodes[idx - 1].next = idx;
        }
        nodes.push_back(node);
        i += len;
    }

    return nodes;
}

}  // namespace

void Tokenizer::rebuild_vocab_views() {
    key_storage_.clear();
    token_id_view_.clear();
    merge_rank_view_.clear();

    const size_t n = vocab_.size();
    key_storage_.reserve(n);
    for (size_t id = 0; id < n; ++id) {
        key_storage_.push_back(vocab_.get_token(static_cast<int64_t>(id)));
    }

    token_id_view_.reserve(n);
    merge_rank_view_.reserve(n);
    for (size_t id = 0; id < n; ++id) {
        const std::string& tok = key_storage_[id];
        if (tok.empty()) {
            continue;
        }
        const int64_t signed_id = static_cast<int64_t>(id);
        const std::string_view sv(tok);
        token_id_view_[sv] = signed_id;
        if (tok.size() >= 2) {
            merge_rank_view_[sv] = signed_id;
        }
    }
}

bool Tokenizer::load(const std::string& vocab_path) {
    Vocab new_vocab;
    if (!new_vocab.load(vocab_path)) {
        return false;
    }

    vocab_ = std::move(new_vocab);
    explicit_merges_ = false;
    pair_merges_.clear();
    rebuild_vocab_views();

    std::cerr << "Tokenizer: ready with " << vocab_.size() << " tokens\n";
    return true;
}

bool Tokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    std::error_code ec;
    if (std::filesystem::is_directory(merges_path, ec)) {
        std::cerr << "Tokenizer: merges path is a directory: " << merges_path << "\n";
        return false;
    }

    Vocab new_vocab;
    if (!new_vocab.load(vocab_path)) {
        return false;
    }

    std::ifstream file(merges_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Tokenizer: cannot open merges file " << merges_path << "\n";
        return false;
    }

    std::unordered_map<uint64_t, PairRule> new_pair_merges;
    std::string line;
    int64_t rank = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const size_t sep = line.find(' ');
        if (sep == std::string::npos || sep == 0 || sep + 1 >= line.size()) {
            std::cerr << "Tokenizer: invalid merge line in " << merges_path << "\n";
            return false;
        }
        const std::string left = line.substr(0, sep);
        const std::string right = line.substr(sep + 1);
        const int64_t left_id = new_vocab.get_id(left);
        const int64_t right_id = new_vocab.get_id(right);
        const int64_t merged_id = new_vocab.get_id(left + right);
        if (left_id < 0 || right_id < 0 || merged_id < 0) {
            continue;
        }
        const uint64_t key = pack_pair_key(left_id, right_id);
        if (new_pair_merges.find(key) == new_pair_merges.end()) {
            new_pair_merges[key] = PairRule{rank++, merged_id};
        }
    }
    if (file.bad()) {
        std::cerr << "Tokenizer: failed reading merges file " << merges_path << "\n";
        return false;
    }

    vocab_ = std::move(new_vocab);
    explicit_merges_ = true;
    pair_merges_ = std::move(new_pair_merges);
    rebuild_vocab_views();

    std::cerr << "Tokenizer: ready with " << vocab_.size() << " tokens and "
              << pair_merges_.size() << " explicit BPE merges\n";
    return true;
}

std::vector<int64_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int64_t> ids;
    if (text.empty()) {
        return ids;
    }

    std::vector<SpanNode> nodes = split_utf8_spans(text);
    const size_t count = nodes.size();
    if (count == 0) {
        return ids;
    }

    for (size_t i = 0; i < count; ++i) {
        const std::string_view sv(text.data() + nodes[i].start, nodes[i].len);
        auto it = token_id_view_.find(sv);
        nodes[i].token_id = (it != token_id_view_.end()) ? it->second : -1;
    }

    std::priority_queue<
        MergeCandidate,
        std::vector<MergeCandidate>,
        std::greater<MergeCandidate>>
        heap;

    auto push_if_mergeable = [&](size_t left_idx) {
        if (left_idx == kNoIndex || !nodes[left_idx].alive) {
            return;
        }
        const size_t right_idx = nodes[left_idx].next;
        if (right_idx == kNoIndex || !nodes[right_idx].alive) {
            return;
        }

        if (explicit_merges_) {
            const int64_t lid = nodes[left_idx].token_id;
            const int64_t rid = nodes[right_idx].token_id;
            if (lid < 0 || rid < 0) {
                return;
            }
            auto it = pair_merges_.find(pack_pair_key(lid, rid));
            if (it != pair_merges_.end()) {
                heap.push(MergeCandidate{
                    it->second.rank,
                    left_idx,
                    right_idx,
                    it->second.merged_id,
                    nodes[left_idx].version,
                    nodes[right_idx].version,
                });
            }
            return;
        }

        // Contiguous zero-copy string_view lookup directly into `text`.
        const std::string_view pair_sv(
            text.data() + nodes[left_idx].start,
            nodes[left_idx].len + nodes[right_idx].len);
        auto it = merge_rank_view_.find(pair_sv);
        if (it != merge_rank_view_.end()) {
            heap.push(MergeCandidate{
                it->second,
                left_idx,
                right_idx,
                it->second,
                nodes[left_idx].version,
                nodes[right_idx].version,
            });
        }
    };

    for (size_t i = 0; i + 1 < count; ++i) {
        push_if_mergeable(i);
    }

    while (!heap.empty()) {
        const MergeCandidate best = heap.top();
        heap.pop();

        SpanNode& left = nodes[best.left];
        SpanNode& right = nodes[best.right];
        if (!left.alive || !right.alive || left.next != best.right ||
            left.version != best.left_ver || right.version != best.right_ver) {
            continue;
        }

        left.len += right.len;
        left.token_id = best.merged_id;
        left.version += 1;
        left.next = right.next;
        right.alive = false;
        if (right.next != kNoIndex) {
            nodes[right.next].prev = best.left;
        }

        if (left.prev != kNoIndex) {
            push_if_mergeable(left.prev);
        }
        if (left.next != kNoIndex) {
            push_if_mergeable(best.left);
        }
    }

    ids.reserve(count);
    for (size_t cur = 0; cur != kNoIndex; cur = nodes[cur].next) {
        if (nodes[cur].alive && nodes[cur].token_id >= 0) {
            ids.push_back(nodes[cur].token_id);
        }
    }
    return ids;
}

std::vector<std::vector<int64_t>> Tokenizer::encode_batch(
    const std::vector<std::string>& texts,
    size_t num_threads) const {
    const size_t n = texts.size();
    std::vector<std::vector<int64_t>> results(n);
    if (n == 0) {
        return results;
    }

    size_t threads = num_threads;
    if (threads == 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        threads = (hw > 0u) ? static_cast<size_t>(hw) : 1u;
    }
    threads = std::min(threads, n);

    if (threads <= 1) {
        for (size_t i = 0; i < n; ++i) {
            results[i] = encode(texts[i]);
        }
        return results;
    }

    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (size_t t = 0; t < threads; ++t) {
        const size_t begin = (n * t) / threads;
        const size_t end = (n * (t + 1)) / threads;
        workers.emplace_back([this, &texts, &results, begin, end]() {
            for (size_t i = begin; i < end; ++i) {
                results[i] = encode(texts[i]);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    return results;
}

std::string Tokenizer::decode(const std::vector<int64_t>& tokens) const {
    std::string out;
    out.reserve(tokens.size() * 4);
    for (int64_t id : tokens) {
        if (id >= 0 && static_cast<size_t>(id) < key_storage_.size()) {
            out += key_storage_[static_cast<size_t>(id)];
        }
    }
    return out;
}

BenchmarkResult Tokenizer::benchmark(
    std::string_view seed_text,
    size_t target_bytes,
    size_t num_threads) const {
    BenchmarkResult res;
    if (seed_text.empty() || target_bytes == 0) {
        return res;
    }

    // Build deterministic 4 KB chunk documents totaling ~target_bytes.
    constexpr size_t kChunkTarget = 4096;
    std::string chunk;
    chunk.reserve(kChunkTarget + seed_text.size());
    while (chunk.size() < kChunkTarget) {
        if (!chunk.empty()) {
            chunk.push_back(' ');
        }
        chunk.append(seed_text.data(), seed_text.size());
    }

    const size_t doc_count = std::max<size_t>(1, (target_bytes + chunk.size() - 1) / chunk.size());
    std::vector<std::string> docs(doc_count, chunk);

    size_t threads = num_threads;
    if (threads == 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        threads = (hw > 0u) ? static_cast<size_t>(hw) : 1u;
    }
    threads = std::min(threads, doc_count);

    const auto t0 = std::chrono::steady_clock::now();
    const auto encoded = encode_batch(docs, threads);
    const auto t1 = std::chrono::steady_clock::now();

    size_t total_tokens = 0;
    for (const auto& doc_ids : encoded) {
        total_tokens += doc_ids.size();
    }

    const double elapsed_sec =
        std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
    const size_t total_bytes = doc_count * chunk.size();

    res.total_bytes = total_bytes;
    res.total_tokens = total_tokens;
    res.documents = doc_count;
    res.threads = threads;
    res.elapsed_ms = elapsed_sec * 1000.0;
    res.throughput_mb_per_sec =
        (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / elapsed_sec;
    res.tokens_per_sec = static_cast<double>(total_tokens) / elapsed_sec;
    res.compression_ratio =
        (total_tokens > 0)
            ? static_cast<double>(total_bytes) / static_cast<double>(total_tokens)
            : 0.0;
    res.roundtrip_ok = (!encoded.empty() && decode(encoded[0]) == docs[0]);
    return res;
}

}  // namespace tokenburst
