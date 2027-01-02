// tests/test_tokenizer.cpp
// TokenBurst — test suite.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "tokenizer.h"

using namespace tokenburst;

static int passed = 0;
static int failed = 0;

#define CHECK(cond, msg) do { \
    if (cond) { passed++; printf("PASS: %s\n", msg); } \
    else { failed++; printf("FAIL: %s\n", msg); } \
} while (0)

namespace {

// Isolated temporary file helper for synthetic unit-test fixtures.
struct TempFile {
    std::filesystem::path path;

    TempFile(const std::string& name, const std::string& contents) {
        path = std::filesystem::temp_directory_path() / ("tokenburst_test_" + name);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    std::string str() const { return path.string(); }
};

}  // namespace

int main() {
    // ---------- setup ----------
    Tokenizer tok;
    if (!tok.load("data/vocab.json")) {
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
        CHECK(!ids.empty(), "signature sentence -> non-empty");
        CHECK(ids.size() < s.size(), "signature sentence compresses vs raw chars");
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
        auto ids = tok.encode("zzz");
        CHECK(ids.empty(), "unknown chars -> empty tokens");
    }
    {
        auto ids = tok.encode("!!!");
        CHECK(ids.empty(), "punctuation not in vocab -> empty");
    }
    {
        std::vector<int64_t> empty;
        CHECK(tok.decode(empty).empty(), "decode empty -> empty string");
    }

    // ---------- unknown & negative id ----------
    {
        std::string s = tok.vocab().get_token(999999);
        CHECK(s.empty(), "unknown token ID -> empty string");
        CHECK(tok.vocab().get_token(-1).empty(), "negative token ID -> empty string");
        CHECK(tok.decode({-1, 0, 999999}) == "T", "decode skips invalid IDs safely");
    }

    // ---------- invalid UTF-8 input safety ----------
    {
        // Invalid 2-byte lead byte 0xC3 followed by valid ASCII 'T' must not swallow 'T'.
        std::string broken_lead = std::string("\xC3", 1) + "T";
        auto ids = tok.encode(broken_lead);
        CHECK(ids.size() == 1 && ids[0] == 0,
              "invalid UTF-8 lead byte does not swallow following ASCII");

        // Lone continuation byte 0x80 followed by "Token".
        std::string lone_cont = std::string("\x80", 1) + "Token";
        CHECK(tok.decode(tok.encode(lone_cont)) == "Token",
              "lone UTF-8 continuation byte does not corrupt following tokens");

        // Truncated 4-byte sequence at EOF.
        std::string trunc_eof = "T" + std::string("\xF0\x9F", 2);
        auto trunc_ids = tok.encode(trunc_eof);
        CHECK(trunc_ids.size() == 1 && trunc_ids[0] == 0,
              "truncated UTF-8 at EOF handled safely");
    }

    // ---------- synthetic JSON parser & escape tests ----------
    {
        TempFile crlf_vocab(
            "crlf_escapes.json",
            "\xEF\xBB\xBF{\r\n"
            "  \"a\": 0,\r\n"
            "  \"b\": 1,\r\n"
            "  \"ab\": 2,\r\n"
            "  \"\\n\\t\\r\\b\\f\\/\\\\\\\"\": 3,\r\n"
            "  \"\\u00e9\": 4,\r\n"
            "  \"\\uD83D\\uDE00\": 5\r\n"
            "}\r\n");

        Tokenizer custom;
        CHECK(custom.load(crlf_vocab.str()), "load CRLF + BOM + JSON escapes + surrogate pair");
        CHECK(custom.vocab().size() == 6, "custom vocab size is 6");
        CHECK(custom.vocab().get_id("\n\t\r\b\f/\\\"") == 3, "JSON standard escapes decoded");
        CHECK(custom.vocab().get_id("\xC3\xA9") == 4, "BMP \\uXXXX decoded to UTF-8");
        CHECK(custom.vocab().get_id("\xF0\x9F\x98\x80") == 5,
              "UTF-16 surrogate pair decoded to 4-byte UTF-8");

        // Verify BPE merge & UTF-8 round-trip on custom vocab.
        auto ids = custom.encode("ab\xC3\xA9\xF0\x9F\x98\x80");
        CHECK(ids == std::vector<int64_t>({2, 4, 5}),
              "encode merges 'ab' and preserves multi-byte UTF-8 tokens");
        CHECK(custom.decode(ids) == "ab\xC3\xA9\xF0\x9F\x98\x80",
              "round-trip multi-byte UTF-8");
    }

    // ---------- empty vocab object ----------
    {
        TempFile empty_vocab("empty.json", "{ }");
        Vocab v;
        CHECK(v.load(empty_vocab.str()), "empty JSON object '{}' loads cleanly");
        CHECK(v.size() == 0, "empty vocab has size 0");
    }

    // ---------- malformed vocab rejection ----------
    {
        TempFile neg_id("neg_id.json", "{\"a\": -1}");
        Vocab v;
        CHECK(!v.load(neg_id.str()), "reject negative token ID");

        TempFile huge_id("huge_id.json", "{\"a\": 99999999999999999999}");
        CHECK(!v.load(huge_id.str()), "reject overflowing/huge token ID");

        TempFile missing_val("missing_val.json", "{\"a\": }");
        CHECK(!v.load(missing_val.str()), "reject missing token ID value");

        TempFile string_val("string_val.json", "{\"a\": \"0\"}");
        CHECK(!v.load(string_val.str()), "reject non-integer token ID");

        TempFile missing_colon("missing_colon.json", "{\"a\" 0}");
        CHECK(!v.load(missing_colon.str()), "reject missing colon separator");

        TempFile truncated("truncated.json", "{\"a\": 0");
        CHECK(!v.load(truncated.str()), "reject truncated JSON without closing '}'");

        TempFile trailing_garbage("trailing.json", "{\"a\": 0} junk");
        CHECK(!v.load(trailing_garbage.str()), "reject trailing data after '}'");

        TempFile bad_hex("bad_hex.json", "{\"\\u12ZZ\": 0}");
        CHECK(!v.load(bad_hex.str()), "reject invalid \\uXXXX hex digits");

        TempFile unpaired_surrogate("unpaired_surrogate.json", "{\"\\uD83D\": 0}");
        CHECK(!v.load(unpaired_surrogate.str()), "reject unpaired UTF-16 high surrogate");

        TempFile dup_id("dup_id.json", "{\"a\": 0, \"b\": 0}");
        CHECK(!v.load(dup_id.str()), "reject duplicate token ID");

        TempFile dup_key("dup_key.json", "{\"a\": 0, \"a\": 1}");
        CHECK(!v.load(dup_key.str()), "reject duplicate token key");

        CHECK(!v.load("src"), "reject directory path as vocab");
        CHECK(!v.load("nonexistent_vocab_file_12345.json"), "reject missing vocab file");
    }

    // ---------- reload safety (no stale merges or corrupted state) ----------
    {
        TempFile vocab_a("reload_a.json", "{\"x\": 0, \"y\": 1, \"xy\": 2}");
        TempFile vocab_b("reload_b.json", "{\"x\": 0, \"y\": 1}");
        TempFile vocab_bad("reload_bad.json", "{\"x\": -5}");

        Tokenizer reload_tok;
        CHECK(reload_tok.load(vocab_a.str()), "load initial vocab A");
        CHECK(reload_tok.encode("xy") == std::vector<int64_t>({2}),
              "vocab A merges 'xy' -> [2]");

        // Failed reload must preserve previously loaded vocab A.
        CHECK(!reload_tok.load(vocab_bad.str()), "failed reload returns false");
        CHECK(reload_tok.encode("xy") == std::vector<int64_t>({2}),
              "failed reload preserves previous tokenizer state");

        // Reloading vocab B must clear stale 'xy' merge rank from vocab A.
        CHECK(reload_tok.load(vocab_b.str()), "reload vocab B succeeds");
        CHECK(reload_tok.encode("xy") == std::vector<int64_t>({0, 1}),
              "reload clears stale merge_rank entries");
    }

    // ---------- explicit merges.txt priority order ----------
    {
        TempFile m_vocab(
            "merges_vocab.json",
            "{\"a\": 0, \"b\": 1, \"c\": 2, \"ab\": 3, \"bc\": 4, \"abc\": 5}");
        // Prioritize 'b c' BEFORE 'a b', so 'abc' must merge b+c -> bc first (not a+b).
        TempFile m_rules("merges_rules.txt", "#version: 0.2\nb c\na b\n");
        TempFile m_bad("merges_bad.txt", "invalid_line_without_space\n");

        Tokenizer mtok;
        CHECK(mtok.load(m_vocab.str(), m_rules.str()), "load vocab + explicit merges.txt");
        CHECK(mtok.merge_count() == 2, "explicit merges.txt loaded 2 rules");
        CHECK(mtok.encode("abc") == std::vector<int64_t>({0, 4}),
              "explicit merges.txt enforces b+c priority over a+b");
        CHECK(mtok.decode(mtok.encode("abc")) == "abc",
              "explicit merges.txt round-trip decode matches");
        CHECK(!mtok.load(m_vocab.str(), m_bad.str()),
              "reject malformed merges.txt and preserve previous state");
        CHECK(mtok.encode("abc") == std::vector<int64_t>({0, 4}),
              "failed merges reload preserves prior merge table");
    }

    // ---------- parallel encode_batch exact determinism ----------
    {
        std::vector<std::string> batch;
        const std::string base = "Tokenburst burns fast, its working.";
        for (size_t i = 0; i < 64; ++i) {
            batch.push_back((i % 2 == 0) ? base : (base + " " + base));
        }
        auto single = tok.encode_batch(batch, 1);
        auto parallel = tok.encode_batch(batch, 4);
        CHECK(single == parallel, "encode_batch(4 threads) matches single-threaded output exactly");
        CHECK(single.size() == 64 && tok.decode(parallel[0]) == base,
              "parallel encode_batch decodes cleanly");
    }

    // ---------- O(N log N) large-document stress + benchmark ----------
    {
        std::string large;
        const std::string phrase = "Tokenburst burns fast, its working. ";
        large.reserve(100000);
        while (large.size() < 100000) {
            large += phrase;
        }
        auto ids = tok.encode(large);
        CHECK(!ids.empty() && ids.size() < large.size(),
              "100KB document compresses via O(N log N) heap BPE");
        CHECK(tok.decode(ids) == large,
              "100KB document round-trip decode matches byte-for-byte");

        BenchmarkResult bm = tok.benchmark("Tokenburst burns fast, its working.", 65536, 2);
        CHECK(bm.roundtrip_ok && bm.total_bytes >= 65536 && bm.throughput_mb_per_sec > 0.0,
              "benchmark() runs cleanly and verifies round-trip");
    }

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
