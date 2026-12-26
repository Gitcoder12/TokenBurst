// src/main.cpp
// TokenBurst — CLI entry point.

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
    printf("TokenBurst v0.2\n");
    printf("Usage:\n");
    printf("  %s --vocab <path> \"text to encode\"\n", name);
    printf("  %s --vocab <path> --file <path>\n", name);
    printf("  %s --help\n", name);
    printf("\nExample:\n");
    printf("  %s --vocab data/vocab.json \"Tokenburst burns fast, its working.\"\n", name);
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

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string vocab_path;
    std::string text;
    std::string file_path;
    bool has_text = false;
    bool positional_only = false;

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
            if (arg == "--vocab") {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --vocab requires a path argument\n");
                    return 1;
                }
                vocab_path = argv[++i];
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
    if (!tok.load(vocab_path)) {
        fprintf(stderr, "error: failed to load vocab\n");
        return 1;
    }

    // Read text from file if provided
    if (!file_path.empty()) {
        if (!read_file_contents(file_path, text)) {
            return 1;
        }
    }

    if (text.empty()) {
        fprintf(stderr, "error: no input text\n");
        return 1;
    }

    // Encode
    std::vector<int64_t> tokens = tok.encode(text);

    // Print tokens
    printf("Input length: %zu bytes\n", text.size());
    printf("Token count:  %zu\n", tokens.size());
    printf("Tokens: ");
    for (size_t i = 0; i < tokens.size(); ++i) {
        printf("%lld", static_cast<long long>(tokens[i]));
        if (i + 1 < tokens.size()) printf(", ");
    }
    printf("\n");

    // Round-trip test
    std::string decoded = tok.decode(tokens);
    printf("\nDecoded: ");
    if (!decoded.empty()) {
        (void)fwrite(decoded.data(), 1, decoded.size(), stdout);
    }
    printf("\n");

    return 0;
}
