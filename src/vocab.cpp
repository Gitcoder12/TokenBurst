// src/vocab.cpp
// TokenBurst — Vocabulary loader implementation.

#include "vocab.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <utility>

namespace tokenburst {

namespace {

constexpr int64_t kMaxTokenId = 10000000;

bool is_json_ws(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

void skip_ws(const std::string& content, size_t& i) {
    while (i < content.size() && is_json_ws(content[i])) {
        ++i;
    }
}

bool parse_hex4(const std::string& content, size_t pos, uint32_t& out) {
    if (pos + 4 > content.size()) {
        return false;
    }
    uint32_t cp = 0;
    for (size_t k = 0; k < 4; ++k) {
        char c = content[pos + k];
        cp <<= 4;
        if (c >= '0' && c <= '9') {
            cp |= static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            cp |= static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            cp |= static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
    }
    out = cp;
    return true;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800u) {
        out += static_cast<char>(0xC0u | (cp >> 6));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        out += static_cast<char>(0xE0u | (cp >> 12));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else {
        out += static_cast<char>(0xF0u | (cp >> 18));
        out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    }
}

bool parse_json_string(const std::string& content, size_t& i, std::string& out) {
    const size_t n = content.size();
    if (i >= n || content[i] != '"') {
        return false;
    }
    ++i;  // skip opening quote
    out.clear();

    while (i < n && content[i] != '"') {
        unsigned char uc = static_cast<unsigned char>(content[i]);
        if (uc < 0x20u) {
            return false;  // unescaped control character
        }
        if (content[i] == '\\') {
            if (i + 1 >= n) {
                return false;
            }
            char esc = content[i + 1];
            switch (esc) {
                case '"':  out += '"';  i += 2; break;
                case '\\': out += '\\'; i += 2; break;
                case '/':  out += '/';  i += 2; break;
                case 'b':  out += '\b'; i += 2; break;
                case 'f':  out += '\f'; i += 2; break;
                case 'n':  out += '\n'; i += 2; break;
                case 'r':  out += '\r'; i += 2; break;
                case 't':  out += '\t'; i += 2; break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(content, i + 2, cp)) {
                        return false;
                    }
                    i += 6;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        // High surrogate must be followed by a low surrogate.
                        if (i + 6 > n || content[i] != '\\' || content[i + 1] != 'u') {
                            return false;
                        }
                        uint32_t low = 0;
                        if (!parse_hex4(content, i + 2, low) ||
                            low < 0xDC00u || low > 0xDFFFu) {
                            return false;
                        }
                        i += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false;  // unpaired low surrogate
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return false;
            }
        } else {
            out += content[i++];
        }
    }

    if (i >= n || content[i] != '"') {
        return false;
    }
    ++i;  // skip closing quote
    return true;
}

}  // namespace

bool Vocab::load(const std::string& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        std::cerr << "Vocab: path is a directory: " << path << "\n";
        return false;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Vocab: cannot open " << path << "\n";
        return false;
    }

    std::ostringstream buf;
    buf << file.rdbuf();
    if (file.bad()) {
        std::cerr << "Vocab: failed reading " << path << "\n";
        return false;
    }
    std::string content = buf.str();

    size_t i = 0;
    const size_t n = content.size();

    // Skip optional UTF-8 BOM.
    if (n >= 3 &&
        static_cast<unsigned char>(content[0]) == 0xEFu &&
        static_cast<unsigned char>(content[1]) == 0xBBu &&
        static_cast<unsigned char>(content[2]) == 0xBFu) {
        i = 3;
    }

    skip_ws(content, i);
    if (i >= n || content[i] != '{') {
        std::cerr << "Vocab: invalid JSON in " << path << " (expected '{')\n";
        return false;
    }
    ++i;

    std::unordered_map<std::string, int64_t> new_token_to_id;
    std::vector<std::string> new_id_to_token;
    std::vector<bool> id_assigned;

    skip_ws(content, i);
    if (i < n && content[i] == '}') {
        ++i;
    } else {
        while (true) {
            skip_ws(content, i);
            std::string key;
            if (!parse_json_string(content, i, key)) {
                std::cerr << "Vocab: invalid token string in " << path << "\n";
                return false;
            }

            skip_ws(content, i);
            if (i >= n || content[i] != ':') {
                std::cerr << "Vocab: expected ':' after token in " << path << "\n";
                return false;
            }
            ++i;

            skip_ws(content, i);
            if (i >= n) {
                std::cerr << "Vocab: missing token ID in " << path << "\n";
                return false;
            }
            if (content[i] == '-') {
                std::cerr << "Vocab: negative token ID not allowed in " << path << "\n";
                return false;
            }
            if (content[i] < '0' || content[i] > '9') {
                std::cerr << "Vocab: expected non-negative integer ID in " << path << "\n";
                return false;
            }

            int64_t id = 0;
            while (i < n && content[i] >= '0' && content[i] <= '9') {
                int64_t digit = static_cast<int64_t>(content[i] - '0');
                if (id > (kMaxTokenId - digit) / 10) {
                    std::cerr << "Vocab: token ID exceeds maximum supported value in "
                              << path << "\n";
                    return false;
                }
                id = id * 10 + digit;
                ++i;
            }

            const size_t uid = static_cast<size_t>(id);
            if (new_token_to_id.find(key) != new_token_to_id.end()) {
                std::cerr << "Vocab: duplicate token '" << key << "' in " << path << "\n";
                return false;
            }
            if (uid < id_assigned.size() && id_assigned[uid]) {
                std::cerr << "Vocab: duplicate token ID " << id << " in " << path << "\n";
                return false;
            }

            new_token_to_id.emplace(key, id);
            if (uid >= new_id_to_token.size()) {
                new_id_to_token.resize(uid + 1);
                id_assigned.resize(uid + 1, false);
            }
            new_id_to_token[uid] = std::move(key);
            id_assigned[uid] = true;

            skip_ws(content, i);
            if (i >= n) {
                std::cerr << "Vocab: unexpected end of JSON in " << path << "\n";
                return false;
            }
            if (content[i] == ',') {
                ++i;
                continue;
            }
            if (content[i] == '}') {
                ++i;
                break;
            }
            std::cerr << "Vocab: expected ',' or '}' in " << path << "\n";
            return false;
        }
    }

    skip_ws(content, i);
    if (i != n) {
        std::cerr << "Vocab: unexpected trailing data in " << path << "\n";
        return false;
    }

    token_to_id_ = std::move(new_token_to_id);
    id_to_token_ = std::move(new_id_to_token);

    std::cerr << "Vocab: loaded " << id_to_token_.size() << " tokens\n";
    return true;
}

int64_t Vocab::get_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return (it != token_to_id_.end()) ? it->second : -1;
}

std::string Vocab::get_token(int64_t id) const {
    if (id < 0) return "";
    const size_t uid = static_cast<size_t>(id);
    if (uid >= id_to_token_.size()) return "";
    return id_to_token_[uid];
}

}  // namespace tokenburst
