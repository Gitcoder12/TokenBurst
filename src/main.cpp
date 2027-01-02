// src/main.cpp
// TokenBurst — High-performance C++17 BPE tokenizer CLI.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer.h"
#include "vocab.h"

using namespace tokenburst;

static void print_usage(const char* prog) {
    const char* name = (prog && prog[0] != '\0') ? prog : "burst_cpu";
    printf("TokenBurst v1.0 (O(N log N) Heap BPE + Parallel Batch Engine)\n");
    printf("Usage:\n");
    printf("  %s --vocab <path> [--merges <path>] [--json] \"text to encode\"\n", name);
    printf("  %s --vocab <path> [--merges <path>] [--json] --file <path>\n", name);
    printf("  %s --vocab <path> [--merges <path>] --benchmark <bytes> [--threads <n>] [--json] [seed]\n", name);
    printf("  %s --help\n", name);
    printf("\nExample:\n");
    printf("  %s --vocab data/vocab.json \"Tokenburst burns fast, its working.\"\n", name);
    printf("  %s --vocab data/vocab.json --benchmark 524288 --threads 4 --json\n", name);
}

static bool read_file_contents(const std::string& path, std::string& out) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        fprintf(stderr, "error: %s is a directory\n", path.c_str());
        return false;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "error: cannot open %s\n", path.c_str());
        return false;
    }

    std::ostringstream buf;
    buf << file.rdbuf();
    if (file.bad()) {
        fprintf(stderr, "error: failed reading %s\n", path.c_str());
        return false;
    }

    out = buf.str();
    return true;
}

static bool parse_positive_size(const char* raw, size_t& out) {
    if (!raw || raw[0] == '\0' || raw[0] == '-') {
        return false;
    }
    char* end = nullptr;
    unsigned long long val = std::strtoull(raw, &end, 10);
    if (!end || *end != '\0' || val == 0) {
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
}

static std::string escape_json(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string vocab_path;
    std::string merges_path;
    std::string text;
    std::string file_path;
    bool has_text = false;
    bool positional_only = false;
    bool json_output = false;
    size_t benchmark_bytes = 0;
    size_t num_threads = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (!positional_only) {
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "--") {
                positional_only = true;
                continue;
            }
            if (arg == "--json") {
                json_output = true;
                continue;
            }
            if (arg == "--vocab") {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --vocab requires a path argument\n");
                    return 1;
                }
                vocab_path = argv[++i];
                continue;
            }
            if (arg == "--merges") {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --merges requires a path argument\n");
                    return 1;
                }
                merges_path = argv[++i];
                continue;
            }
            if (arg == "--file") {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --file requires a path argument\n");
                    return 1;
                }
                file_path = argv[++i];
                continue;
            }
            if (arg == "--benchmark") {
                if (i + 1 >= argc || !parse_positive_size(argv[++i], benchmark_bytes)) {
                    fprintf(stderr, "error: --benchmark requires a positive byte count\n");
                    return 1;
                }
                continue;
            }
            if (arg == "--threads") {
                if (i + 1 >= argc || !parse_positive_size(argv[++i], num_threads)) {
                    fprintf(stderr, "error: --threads requires a positive integer\n");
                    return 1;
                }
                continue;
            }
            if (arg.size() > 1 && arg[0] == '-') {
                fprintf(stderr, "error: unknown option '%s' (use --help for usage)\n",
                        arg.c_str());
                return 1;
            }
        }

        if (has_text) {
            fprintf(stderr,
                    "error: unexpected extra argument '%s' (quote multi-word text)\n",
                    arg.c_str());
            return 1;
        }
        text = arg;
        has_text = true;
    }

    if (vocab_path.empty()) {
        fprintf(stderr, "error: --vocab <path> required\n");
        return 1;
    }

    if (has_text && !file_path.empty()) {
        fprintf(stderr, "error: specify either input text or --file, not both\n");
        return 1;
    }

    Tokenizer tok;
    const bool loaded = merges_path.empty()
        ? tok.load(vocab_path)
        : tok.load(vocab_path, merges_path);
    if (!loaded) {
        fprintf(stderr, "error: failed to load vocab/merges\n");
        return 1;
    }

    if (!file_path.empty()) {
        if (!read_file_contents(file_path, text)) {
            return 1;
        }
    }

    if (benchmark_bytes > 0) {
        const std::string seed =
            text.empty() ? "Tokenburst burns fast, its working." : text;
        const BenchmarkResult b = tok.benchmark(seed, benchmark_bytes, num_threads);
        if (json_output) {
            printf(
                "{\"engine\":\"tokenburst-cpp17-heap-bpe\",\"total_bytes\":%zu,"
                "\"total_tokens\":%zu,\"documents\":%zu,\"threads\":%zu,"
                "\"elapsed_ms\":%.3f,\"throughput_mb_per_sec\":%.2f,"
                "\"tokens_per_sec\":%.0f,\"compression_ratio\":%.3f,"
                "\"roundtrip_ok\":%s}\n",
                b.total_bytes, b.total_tokens, b.documents, b.threads,
                b.elapsed_ms, b.throughput_mb_per_sec, b.tokens_per_sec,
                b.compression_ratio, b.roundtrip_ok ? "true" : "false");
        } else {
            printf("TokenBurst Benchmark (O(N log N) Heap BPE):\n");
            printf("  Bytes:       %zu (%zu docs, %zu threads)\n",
                   b.total_bytes, b.documents, b.threads);
            printf("  Tokens:      %zu (%.2fx compression)\n",
                   b.total_tokens, b.compression_ratio);
            printf("  Elapsed:     %.2f ms\n", b.elapsed_ms);
            printf("  Throughput:  %.2f MB/s (%.0f tokens/s)\n",
                   b.throughput_mb_per_sec, b.tokens_per_sec);
            printf("  Round-trip:  %s\n", b.roundtrip_ok ? "PASS" : "FAIL");
        }
        return b.roundtrip_ok ? 0 : 1;
    }

    if (text.empty()) {
        fprintf(stderr, "error: no input text\n");
        return 1;
    }

    std::vector<int64_t> tokens = tok.encode(text);
    std::string decoded = tok.decode(tokens);

    if (json_output) {
        printf("{\"input_bytes\":%zu,\"token_count\":%zu,\"tokens\":[",
               text.size(), tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            printf("%lld", static_cast<long long>(tokens[i]));
            if (i + 1 < tokens.size()) printf(",");
        }
        printf("],\"decoded\":\"%s\"}\n", escape_json(decoded).c_str());
        return 0;
    }

    printf("Input length: %zu bytes\n", text.size());
    printf("Token count:  %zu\n", tokens.size());
    printf("Tokens: ");
    for (size_t i = 0; i < tokens.size(); ++i) {
        printf("%lld", static_cast<long long>(tokens[i]));
        if (i + 1 < tokens.size()) printf(", ");
    }
    printf("\n");

    printf("\nDecoded: ");
    if (!decoded.empty()) {
        (void)fwrite(decoded.data(), 1, decoded.size(), stdout);
    }
    printf("\n");

    return 0;
}
