// src/tokenizer.h
// TokenBurst — character-level BPE tokenizer interface.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vocab.h"

namespace tokenburst {

class Tokenizer {
public:
    Tokenizer() = default;

    // Load vocabulary and the explicit ranked merge table.
    bool load(
        const std::string& vocab_path,
        const std::string& merges_path = "data/merges.txt"
    );

    // Encode a single UTF-8 text into token IDs.
    std::vector<int64_t> encode(const std::string& text) const;

    // Decode token IDs back into text.
    std::string decode(const std::vector<int64_t>& tokens) const;

    // Access vocabulary.
    const Vocab& vocab() const { return vocab_; }

private:
    using MergePair = std::pair<int64_t, int64_t>;

    struct MergePairHash {
        size_t operator()(const MergePair& pair) const noexcept;
    };

    std::vector<std::string> split_utf8(const std::string& text) const;
    std::vector<std::string> apply_bpe(std::vector<std::string> tokens) const;
    std::pair<size_t, std::string> find_best_merge(
        const std::vector<std::string>& tokens
    ) const;

    Vocab vocab_;
    // Key is (left token ID, right token ID); lower rank merges first.
    std::unordered_map<MergePair, int, MergePairHash> merge_rank_;
};

}  // namespace tokenburst
