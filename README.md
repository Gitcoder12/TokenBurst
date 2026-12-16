# TokenBurst

**A C++17 character-level byte-pair encoding (BPE) prototype with explicit merge ranks.**

TokenBurst maps UTF-8 code points to vocabulary IDs and repeatedly applies the ranked adjacent-token merges defined in `data/merges.txt`. The vocabulary and merge table are separate inputs: token IDs do not imply merge priority.

## TokenBurst Character BPE v1

- `data/vocab.json` maps token strings to non-negative integer IDs.
- `data/merges.txt` contains one pair of token IDs per line.
- Merge line order defines rank: earlier lines have higher merge priority.
- Every merge must produce a token present in the vocabulary.
- Unknown input characters, malformed UTF-8, invalid merge rows, and unknown decode IDs produce explicit errors.
- Encoding and decoding are tested with the repository's signature sentence and selected vocabulary entries.

### Merge-table format

```text
# left_token_id right_token_id
0 1
2 3
3 4
```

Each line joins the tokens currently represented by the left and right IDs. The merged string must already exist in `vocab.json`. The first available pair in the file has the highest priority.

## Compatibility boundary

TokenBurst v1 is a **custom character-level BPE format**. It does not implement GPT-2 byte-level pre-tokenization, the GPT-2 byte-to-Unicode mapping, tiktoken's encoding rules, or the canonical GPT-2 merge table. It is therefore not claimed to be compatible with GPT-2, tiktoken, or another external tokenizer.

The current vocabulary is a small demonstration vocabulary. Inputs containing characters not represented by the initial vocabulary raise an error; they are not silently dropped or replaced.

## Build

CPU-only build:

```bash
cmake -S . -B build -DTOKENBURST_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The CPU build and tests run in GitHub Actions on pushes and pull requests targeting `main` or `unified`.

## Run

Encode text using the bundled vocabulary and merge table:

```bash
./build/burst_cpu --vocab data/vocab.json --merges data/merges.txt "Tokenburst burns fast, its working."
```

Encode a file:

```bash
./build/burst_cpu --vocab data/vocab.json --merges data/merges.txt --file input.txt
```

The CLI prints token IDs and the decoded round-trip text. It exits with an error if the input cannot be represented or the round trip fails.

## Project structure

```text
TokenBurst/
├── src/
│   ├── main.cpp
│   ├── tokenizer.cpp
│   ├── tokenizer.h
│   ├── vocab.cpp
│   └── vocab.h
├── data/
│   ├── vocab.json
│   └── merges.txt
├── tests/
│   └── test_tokenizer.cpp
├── CMakeLists.txt
└── README.md
```

## Validation and limitations

- The signature sentence is expected to encode to vocabulary token ID 65 using the explicit merge table.
- Unit tests cover known words, selected phrase merges, round trips, deterministic output, unknown-token errors, invalid decode IDs, and incomplete UTF-8 input.
- CUDA compilation and CPU/GPU equivalence are not covered by the current CI workflow.
- Streaming, multi-document batching, parallel tokenization, Python bindings, and HTTP serving are not established by this implementation.
- Historical throughput figures have not been independently reproduced and are not presented as performance guarantees.
- This is a prototype, not a production tokenizer.

## License

Apache-2.0. See [LICENSE](LICENSE).
