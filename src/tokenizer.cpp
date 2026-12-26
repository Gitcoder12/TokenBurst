// src/tokenizer.cpp
// TokenBurst — BPE tokenizer implementation.

#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <utility>

namespace tokenburst {

namespace {

bool is_utf8_cont(unsigned char b) {
    return (b & 0xC0u) == 0x80u;
}

}  // namespace

bool Tokenizer::load(const std::string& vocab_path) {
    Vocab new_vocab;
    if (!new_vocab.load(vocab_path)) {
        return false;
    }

    // Build merge rank table from vocab.
    // In GPT-2 vocab, merged tokens contain the pair concatenated.
    // We derive merges: for each token, its two-child split has lower rank.
    // Simplified: rank = token ID (lower ID = merged earlier).
    std::unordered_map<std::string, int64_t> new_merge_rank;
    for (size_t id = 0; id < new_vocab.size(); ++id) {
        const int64_t signed_id = static_cast<int64_t>(id);
        std::string tok = new_vocab.get_token(signed_id);
        if (tok.size() >= 2) {
            new_merge_rank[std::move(tok)] = signed_id;
        }
    }

    vocab_ = std::move(new_vocab);
    merge_rank_ = std::move(new_merge_rank);

    std::cerr << "Tokenizer: ready with " << vocab_.size() << " tokens\n";
    return true;
}

// Split UTF-8 string into individual character tokens.
std::vector<std::string> Tokenizer::split_utf8(const std::string& text) const {
    std::vector<std::string> out;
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

        out.push_back(text.substr(i, len));
        i += len;
    }
    return out;
}

// Find the best merge pair (lowest rank) in current token list.
std::pair<size_t, std::string> Tokenizer::find_best_merge(
    const std::vector<std::string>& tokens) const {

    constexpr size_t kNoMerge = std::numeric_limits<size_t>::max();
    size_t best_idx = kNoMerge;
    int64_t best_rank = std::numeric_limits<int64_t>::max();
    std::string best_pair;

    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        std::string pair = tokens[i] + tokens[i + 1];
        auto it = merge_rank_.find(pair);
        if (it != merge_rank_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = i;
            best_pair = std::move(pair);
        }
    }

    return {best_idx, std::move(best_pair)};
}

// Apply BPE merges repeatedly until no merge possible.
std::vector<std::string> Tokenizer::apply_bpe(
    std::vector<std::string> tokens) const {

    constexpr size_t kNoMerge = std::numeric_limits<size_t>::max();
    while (tokens.size() > 1) {
        auto [idx, merged] = find_best_merge(tokens);
        if (idx == kNoMerge) break;  // no more merges

        // Replace tokens[idx] and tokens[idx+1] with merged
        tokens[idx] = std::move(merged);
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(idx) + 1);
    }

    return tokens;
}

std::vector<int64_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids;

    if (text.empty()) return ids;

    // Split into UTF-8 characters
    std::vector<std::string> chars = split_utf8(text);

    // Apply BPE merges
    std::vector<std::string> merged = apply_bpe(std::move(chars));

    // Look up IDs
    for (const auto& tok : merged) {
        int64_t id = vocab_.get_id(tok);
        if (id < 0) {
            // Unknown token — skip (or could use <unk>)
            continue;
        }
        ids.push_back(id);
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int64_t>& tokens) const {
    std::string out;
    for (int64_t id : tokens) {
        out += vocab_.get_token(id);
    }
    return out;
}

}  // namespace tokenburst
