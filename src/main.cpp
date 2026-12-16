// src/main.cpp
// TokenBurst — CLI entry point.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "tokenizer.h"

using namespace tokenburst;

static void print_usage() {
    printf("TokenBurst Character BPE v1\n");
    printf("Usage:\n");
    printf("  burst_cpu --vocab <path> --merges <path> \"text to encode\"\n");
    printf("  burst_cpu --vocab <path> --merges <path> --file <path>\n");
    printf("\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string vocab_path;
    std::string merges_path = "data/merges.txt";
    std::string text;
    std::string file_path;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--vocab" && index + 1 < argc) {
            vocab_path = argv[++index];
        } else if (argument == "--merges" && index + 1 < argc) {
            merges_path = argv[++index];
        } else if (argument == "--file" && index + 1 < argc) {
            file_path = argv[++index];
        } else {
            if (!text.empty()) {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", argument.c_str());
                print_usage();
                return 1;
            }
            text = argument;
        }
    }

    if (vocab_path.empty()) {
        fprintf(stderr, "error: --vocab <path> is required\n");
        print_usage();
        return 1;
    }

    Tokenizer tokenizer;
    if (!tokenizer.load(vocab_path, merges_path)) {
        fprintf(stderr, "error: failed to load vocabulary or explicit merge table\n");
        return 1;
    }

    if (!file_path.empty()) {
        FILE* file = fopen(file_path.c_str(), "rb");
        if (!file) {
            fprintf(stderr, "error: cannot open %s\n", file_path.c_str());
            return 1;
        }

        if (fseek(file, 0, SEEK_END) != 0) {
            fprintf(stderr, "error: cannot seek %s\n", file_path.c_str());
            fclose(file);
            return 1;
        }
        const long size = ftell(file);
        if (size < 0 || size > 100 * 1024 * 1024) {
            fprintf(stderr, "error: input file size is invalid or exceeds 100 MiB\n");
            fclose(file);
            return 1;
        }
        if (fseek(file, 0, SEEK_SET) != 0) {
            fprintf(stderr, "error: cannot rewind %s\n", file_path.c_str());
            fclose(file);
            return 1;
        }

        text.resize(static_cast<size_t>(size));
        if (!text.empty()) {
            const size_t read = fread(text.data(), 1, text.size(), file);
            if (read != text.size()) {
                fprintf(stderr, "error: failed to read complete input file\n");
                fclose(file);
                return 1;
            }
        }
        fclose(file);
    }

    if (text.empty()) {
        fprintf(stderr, "error: no input text\n");
        return 1;
    }

    try {
        const std::vector<int64_t> tokens = tokenizer.encode(text);
        const std::string decoded = tokenizer.decode(tokens);

        printf("Input length: %zu bytes\n", text.size());
        printf("Token count:  %zu\n", tokens.size());
        printf("Tokens: ");
        for (size_t index = 0; index < tokens.size(); ++index) {
            printf("%lld", static_cast<long long>(tokens[index]));
            if (index + 1 < tokens.size()) {
                printf(", ");
            }
        }
        printf("\n\nDecoded: %s\n", decoded.c_str());
        if (decoded != text) {
            fprintf(stderr, "error: encode/decode round-trip mismatch\n");
            return 2;
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "error: %s\n", error.what());
        return 2;
    }

    return 0;
}
