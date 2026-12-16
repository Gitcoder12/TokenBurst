// src/vocab.cpp
// TokenBurst — bounded JSON vocabulary loader.

#include "vocab.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace tokenburst {

bool Vocab::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Vocab: cannot open " << path << "\n";
        return false;
    }

    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (file.bad()) {
        std::cerr << "Vocab: failed while reading " << path << "\n";
        return false;
    }
    const std::string content = buffer.str();

    constexpr int64_t kMaxTokenId = 1'000'000;
    size_t position = 0;
    auto skip_whitespace = [&]() {
        while (position < content.size() &&
               (content[position] == ' ' || content[position] == '\n' ||
                content[position] == '\r' || content[position] == '\t')) {
            ++position;
        }
    };

    auto append_code_point = [](unsigned code_point, std::string& output) -> bool {
        if (code_point <= 0x7F) {
            output.push_back(static_cast<char>(code_point));
        } else if (code_point <= 0x7FF) {
            output.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
            output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else if (code_point <= 0xFFFF &&
                   !(code_point >= 0xD800 && code_point <= 0xDFFF)) {
            output.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
            output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else if (code_point <= 0x10FFFF) {
            output.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
            output.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
            output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else {
            return false;
        }
        return true;
    };

    auto parse_hex_quad = [&](unsigned& result) -> bool {
        if (position + 4 > content.size()) {
            return false;
        }
        result = 0;
        for (int index = 0; index < 4; ++index) {
            const char digit = content[position++];
            result <<= 4;
            if (digit >= '0' && digit <= '9') {
                result |= static_cast<unsigned>(digit - '0');
            } else if (digit >= 'a' && digit <= 'f') {
                result |= static_cast<unsigned>(digit - 'a' + 10);
            } else if (digit >= 'A' && digit <= 'F') {
                result |= static_cast<unsigned>(digit - 'A' + 10);
            } else {
                return false;
            }
        }
        return true;
    };

    auto parse_string = [&](std::string& output) -> bool {
        if (position >= content.size() || content[position] != '"') {
            return false;
        }
        ++position;
        output.clear();

        while (position < content.size()) {
            const unsigned char character =
                static_cast<unsigned char>(content[position++]);
            if (character == '"') {
                return true;
            }
            if (character < 0x20) {
                return false;
            }
            if (character != '\\') {
                output.push_back(static_cast<char>(character));
                continue;
            }

            if (position >= content.size()) {
                return false;
            }
            const char escaped = content[position++];
            switch (escaped) {
                case '"': output.push_back('"'); break;
                case '\\': output.push_back('\\'); break;
                case '/': output.push_back('/'); break;
                case 'b': output.push_back('\b'); break;
                case 'f': output.push_back('\f'); break;
                case 'n': output.push_back('\n'); break;
                case 'r': output.push_back('\r'); break;
                case 't': output.push_back('\t'); break;
                case 'u': {
                    unsigned code_point = 0;
                    if (!parse_hex_quad(code_point)) {
                        return false;
                    }
                    if (code_point >= 0xD800 && code_point <= 0xDBFF) {
                        if (position + 2 > content.size() ||
                            content[position] != '\\' ||
                            content[position + 1] != 'u') {
                            return false;
                        }
                        position += 2;
                        unsigned low_surrogate = 0;
                        if (!parse_hex_quad(low_surrogate) ||
                            low_surrogate < 0xDC00 || low_surrogate > 0xDFFF) {
                            return false;
                        }
                        code_point = 0x10000 +
                            ((code_point - 0xD800) << 10) +
                            (low_surrogate - 0xDC00);
                    } else if (code_point >= 0xDC00 && code_point <= 0xDFFF) {
                        return false;
                    }
                    if (!append_code_point(code_point, output)) {
                        return false;
                    }
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    };

    std::unordered_map<std::string, int64_t> parsed_token_to_id;
    std::vector<std::string> parsed_id_to_token;

    skip_whitespace();
    if (position >= content.size() || content[position++] != '{') {
        return false;
    }
    skip_whitespace();
    if (position < content.size() && content[position] == '}') {
        return false;
    }

    while (position < content.size()) {
        std::string token;
        if (!parse_string(token) || token.empty()) {
            return false;
        }

        skip_whitespace();
        if (position >= content.size() || content[position++] != ':') {
            return false;
        }
        skip_whitespace();

        // Vocabulary IDs are non-negative JSON integers only.
        if (position >= content.size() ||
            content[position] < '0' || content[position] > '9') {
            return false;
        }

        int64_t id = 0;
        while (position < content.size() &&
               content[position] >= '0' && content[position] <= '9') {
            const int digit = content[position++] - '0';
            if (id > (std::numeric_limits<int64_t>::max() - digit) / 10) {
                return false;
            }
            id = id * 10 + digit;
        }
        if (id > kMaxTokenId) {
            return false;
        }

        if (parsed_token_to_id.find(token) != parsed_token_to_id.end()) {
            return false;
        }
        const size_t token_index = static_cast<size_t>(id);
        if (token_index < parsed_id_to_token.size() &&
            !parsed_id_to_token[token_index].empty()) {
            return false;
        }

        if (token_index >= parsed_id_to_token.size()) {
            parsed_id_to_token.resize(token_index + 1);
        }
        parsed_id_to_token[token_index] = token;
        parsed_token_to_id.emplace(token, id);

        skip_whitespace();
        if (position >= content.size()) {
            return false;
        }
        if (content[position] == ',') {
            ++position;
            skip_whitespace();
            if (position >= content.size() || content[position] == '}') {
                return false;  // Trailing comma is not valid JSON.
            }
        } else if (content[position] == '}') {
            ++position;
            break;
        } else {
            return false;
        }
    }

    skip_whitespace();
    if (position != content.size() || parsed_id_to_token.empty()) {
        return false;
    }
    for (const auto& token : parsed_id_to_token) {
        if (token.empty()) {
            return false;  // IDs must be contiguous from zero.
        }
    }

    token_to_id_.swap(parsed_token_to_id);
    id_to_token_.swap(parsed_id_to_token);
    std::cerr << "Vocab: loaded " << id_to_token_.size() << " tokens\n";
    return true;
}

int64_t Vocab::get_id(const std::string& token) const {
    const auto it = token_to_id_.find(token);
    return it != token_to_id_.end() ? it->second : -1;
}

std::string Vocab::get_token(int64_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
        return "";
    }
    return id_to_token_[static_cast<size_t>(id)];
}

}  // namespace tokenburst
