// src/tokenizer.cpp
// TokenBurst — character-level BPE tokenizer implementation.

#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace tokenburst {

size_t Tokenizer::MergePairHash::operator()(const MergePair& pair) const noexcept {
    const size_t left = std::hash<int64_t>{}(pair.first);
    const size_t right = std::hash<int64_t>{}(pair.second);
    return left ^ (right + static_cast<size_t>(0x9e3779b9) + (left << 6) + (left >> 2));
}

bool Tokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    merge_rank_.clear();

    if (!vocab_.load(vocab_path)) {
        return false;
    }

    std::ifstream merge_file(merges_path);
    if (!merge_file.is_open()) {
        std::cerr << "Tokenizer: cannot open merge table " << merges_path << "\n";
        return false;
    }

    std::string line;
    int rank = 0;
    size_t line_number = 0;
    while (std::getline(merge_file, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }

        std::istringstream row(line);
        int64_t left_id = -1;
        int64_t right_id = -1;
        std::string extra;
        if (!(row >> left_id >> right_id) || (row >> extra) ||
            left_id < 0 || right_id < 0) {
            std::cerr << "Tokenizer: invalid merge row " << line_number << "\n";
            merge_rank_.clear();
            return false;
        }

        const std::string left_token = vocab_.get_token(left_id);
        const std::string right_token = vocab_.get_token(right_id);
        if (left_token.empty() || right_token.empty()) {
            std::cerr << "Tokenizer: merge row " << line_number
                      << " references an unknown token ID\n";
            merge_rank_.clear();
            return false;
        }

        const std::string merged_token = left_token + right_token;
        if (vocab_.get_id(merged_token) < 0) {
            std::cerr << "Tokenizer: merge row " << line_number
                      << " produces a token absent from the vocabulary\n";
            merge_rank_.clear();
            return false;
        }

        const MergePair key{left_id, right_id};
        if (!merge_rank_.emplace(key, rank).second) {
            std::cerr << "Tokenizer: duplicate merge pair at row " << line_number << "\n";
            merge_rank_.clear();
            return false;
        }
        ++rank;
    }

    if (!merge_file.eof() || rank == 0) {
        std::cerr << "Tokenizer: merge table could not be read or contained no rules\n";
        merge_rank_.clear();
        return false;
    }

    std::cerr << "Tokenizer: ready with " << vocab_.size()
              << " tokens and " << rank << " explicit merges\n";
    return true;
}

// Split UTF-8 string into individual code-point tokens.
std::vector<std::string> Tokenizer::split_utf8(const std::string& text) const {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;

        if (c < 0x80) {
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
        }

        if (i + len > n) {
            throw std::runtime_error("TokenBurst input contains an incomplete UTF-8 sequence");
        }
        for (size_t offset = 1; offset < len; ++offset) {
            const unsigned char continuation = static_cast<unsigned char>(text[i + offset]);
            if ((continuation & 0xC0) != 0x80) {
                throw std::runtime_error("TokenBurst input contains an invalid UTF-8 sequence");
            }
        }

        out.push_back(text.substr(i, len));
        i += len;
    }
    return out;
}

// Find the lowest-ranked available adjacent token-ID pair.
std::pair<size_t, std::string> Tokenizer::find_best_merge(
    const std::vector<std::string>& tokens
) const {
    size_t best_idx = SIZE_MAX;
    int best_rank = INT32_MAX;
    std::string best_pair;

    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        const int64_t left_id = vocab_.get_id(tokens[i]);
        const int64_t right_id = vocab_.get_id(tokens[i + 1]);
        if (left_id < 0 || right_id < 0) {
            continue;
        }

        const auto it = merge_rank_.find(MergePair{left_id, right_id});
        if (it != merge_rank_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = i;
            best_pair = tokens[i] + tokens[i + 1];
        }
    }

    return {best_idx, best_pair};
}

// Apply the explicit BPE merge ranks repeatedly until no pair remains.
std::vector<std::string> Tokenizer::apply_bpe(
    std::vector<std::string> tokens
) const {
    while (tokens.size() > 1) {
        const auto [index, merged] = find_best_merge(tokens);
        if (index == SIZE_MAX) {
            break;
        }

        tokens[index] = merged;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(index + 1));
    }
    return tokens;
}

std::vector<int64_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids;
    if (text.empty()) {
        return ids;
    }

    const std::vector<std::string> characters = split_utf8(text);
    const std::vector<std::string> merged = apply_bpe(characters);

    for (const auto& token : merged) {
        const int64_t id = vocab_.get_id(token);
        if (id < 0) {
            throw std::runtime_error(
                "TokenBurst vocabulary cannot encode input losslessly; "
                "unknown token encountered"
            );
        }
        ids.push_back(id);
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int64_t>& tokens) const {
    std::string output;
    for (const int64_t id : tokens) {
        const std::string token = vocab_.get_token(id);
        if (token.empty()) {
            throw std::out_of_range("TokenBurst cannot decode an unknown token ID");
        }
        output += token;
    }
    return output;
}

}  // namespace tokenburst
