// tests/test_tokenizer.cpp
// TokenBurst — test suite.

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/tokenizer.h"

using namespace tokenburst;

static int passed = 0;
static int failed = 0;

#define CHECK(cond, msg) do { \
    if (cond) { passed++; printf("PASS: %s\n", msg); } \
    else { failed++; printf("FAIL: %s\n", msg); } \
} while (0)

int main() {
    // ---------- setup ----------
    Tokenizer tok;
    if (!tok.load("data/vocab.json", "data/merges.txt")) {
        printf("error: cannot load data/vocab.json — run from repo root\n");
        return 1;
    }
    printf("\n");

    // ---------- vocab tests ----------
    {
        CHECK(tok.vocab().size() > 0, "vocab loaded with tokens");
    }
    {
        CHECK(tok.vocab().get_id("Tokenburst") >= 0, "vocab has 'Tokenburst'");
    }
    {
        CHECK(tok.vocab().get_token(0) == "T", "token ID 0 is 'T'");
    }

    // ---------- single char ----------
    {
        auto ids = tok.encode("T");
        CHECK(ids.size() == 1, "single char 'T' -> 1 token");
    }
    {
        auto ids = tok.encode("o");
        CHECK(ids.size() == 1, "single char 'o' -> 1 token");
    }
    {
        auto ids = tok.encode(" ");
        CHECK(ids.size() == 1, "single space -> 1 token");
    }

    // ---------- known words ----------
    {
        auto ids = tok.encode("Token");
        CHECK(!ids.empty(), "'Token' -> non-empty");
    }
    {
        auto ids = tok.encode("Burst");
        CHECK(!ids.empty(), "'Burst' -> non-empty");
    }
    {
        auto ids = tok.encode("Tokenburst");
        CHECK(!ids.empty(), "'Tokenburst' -> non-empty");
    }
    {
        auto ids = tok.encode("burns");
        CHECK(!ids.empty(), "'burns' -> non-empty");
    }
    {
        auto ids = tok.encode("fast");
        CHECK(!ids.empty(), "'fast' -> non-empty");
    }
    {
        auto ids = tok.encode("its");
        CHECK(!ids.empty(), "'its' -> non-empty");
    }
    {
        auto ids = tok.encode("working");
        CHECK(!ids.empty(), "'working' -> non-empty");
    }

    // ---------- phrases ----------
    {
        auto ids = tok.encode("Tokenburst burns");
        CHECK(!ids.empty(), "'Tokenburst burns' -> non-empty");
    }
    {
        auto ids = tok.encode("burns fast");
        CHECK(!ids.empty(), "'burns fast' -> non-empty");
    }
    {
        auto ids = tok.encode("its working");
        CHECK(!ids.empty(), "'its working' -> non-empty");
    }

    // ---------- signature sentence ----------
    {
        std::string s = "Tokenburst burns fast, its working.";
        auto ids = tok.encode(s);
        printf("  signature: '%s' -> %zu tokens\n", s.c_str(), ids.size());
        CHECK(ids.size() == 1 && ids[0] == 65,
              "explicit merge ranks produce the signature token ID 65");
        CHECK(tok.decode(ids) == s, "signature token decodes losslessly");

    }

    // ---------- round-trip ----------
    {
        std::string s = "Tokenburst burns fast, its working.";
        std::string decoded = tok.decode(tok.encode(s));
        CHECK(decoded == s, "round-trip: signature sentence");
    }
    {
        std::string s = "Token";
        CHECK(tok.decode(tok.encode(s)) == s, "round-trip: 'Token'");
    }
    {
        std::string s = "Burst";
        CHECK(tok.decode(tok.encode(s)) == s, "round-trip: 'Burst'");
    }
    {
        std::string s = "burns";
        CHECK(tok.decode(tok.encode(s)) == s, "round-trip: 'burns'");
    }
    {
        std::string s = "fast";
        CHECK(tok.decode(tok.encode(s)) == s, "round-trip: 'fast'");
    }

    // ---------- explicit BPE v1 merge outputs ----------
    {
        auto ids = tok.encode("Tokenburst");
        CHECK(ids.size() == 1 && ids[0] == 50,
              "Tokenburst uses its explicit vocabulary token");
    }
    {
        auto ids = tok.encode("Tokenburst burns");
        CHECK(ids.size() == 1 && ids[0] == 54,
              "phrase merges follow explicit rank order");
    }
    {
        auto ids = tok.encode("Tokenburst burns fast, its");
        CHECK(ids.size() == 1 && ids[0] == 63,
              "comma-space phrase uses its explicit merge path");
    }
    {
        auto ids = tok.encode("working.");
        CHECK(ids.size() == 1 && ids[0] == 60,
              "working plus full stop uses its explicit merge");
    }

    // ---------- determinism ----------
    {
        std::string s = "Tokenburst burns fast, its working.";
        auto a = tok.encode(s);
        auto b = tok.encode(s);
        CHECK(a == b, "encode is deterministic");
    }

    // ---------- edge cases ----------
    {
        auto ids = tok.encode("");
        CHECK(ids.empty(), "empty input -> empty tokens");
    }
    {
        bool threw = false;
        try {
            (void)tok.encode("zzz");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "unknown characters raise instead of being silently dropped");
    }
    {
        bool threw = false;
        try {
            (void)tok.encode("!!!");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "unsupported punctuation raises instead of losing input");
    }
    {
        std::vector<int64_t> empty;
        CHECK(tok.decode(empty).empty(), "decode empty -> empty string");
    }

    // ---------- invalid token ID and UTF-8 ----------
    {
        bool threw = false;
        try {
            (void)tok.decode({999999});
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw, "decode rejects unknown token IDs");
    }
    {
        bool threw = false;
        try {
            (void)tok.encode(std::string("\xC3", 1));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "encode rejects incomplete UTF-8 sequences");
    }

    // ---------- vocabulary file validation ----------
    {
        const std::string path = "data/.tokenburst-invalid-vocab-test.json";
        const std::vector<std::string> invalid_documents = {
            R"({"negative": -1})",
            R"({"too_large": 99999999999999999999999999999999})",
            R"({"first": 0, "duplicate_id": 0})",
            R"({"gap": 1})",
            R"({"trailing": 0,})",
            R"({"bad_escape": "\q"})"
        };
        Vocab validator;
        bool all_rejected = true;
        for (const auto& document : invalid_documents) {
            {
                std::ofstream output(path, std::ios::binary);
                output << document;
            }
            if (validator.load(path)) {
                all_rejected = false;
            }
            std::remove(path.c_str());
        }
        CHECK(all_rejected, "vocabulary loader rejects malformed or unsafe IDs");
    }
    {
        const std::string path = "data/.tokenburst-valid-vocab-test.json";
        {
            std::ofstream output(path, std::ios::binary);
            output << R"({"A": 0, "B": 1})";
        }
        Vocab validator;
        const bool loaded = validator.load(path);
        std::remove(path.c_str());
        CHECK(loaded && validator.get_id("B") == 1,
              "vocabulary loader accepts a valid contiguous mapping");
    }

    {
        const std::vector<std::string> invalid_utf8 = {
            std::string("\xC0\xAF", 2),      // overlong encoding
            std::string("\xED\xA0\x80", 3),  // UTF-8 encoded surrogate
            std::string("\xF4\x90\x80\x80", 4), // above U+10FFFF
            std::string("\xFF", 1)           // invalid leading byte
        };
        bool all_rejected = true;
        for (const auto& value : invalid_utf8) {
            try {
                (void)tok.encode(value);
                all_rejected = false;
            } catch (const std::runtime_error&) {
            }
        }
        CHECK(all_rejected, "encode rejects invalid UTF-8 code points and leading bytes");
    }

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
