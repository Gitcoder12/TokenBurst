# TokenBurst

> C++ tokenizer prototype for LLM pipelines; CPU and CUDA paths require compatibility and benchmark verification.

TokenBurst converts text into token IDs at scale. Built for LLM training, RAG systems, and inference servers.

---

## What It Does

| Input | Output |
|-------|--------|
| Raw text | Token IDs |
| Batch of docs | Parallel tokenization |
| Streaming input | Constant memory |

---

## Preliminary benchmark (unverified)

Dataset: 10,000 docs, 5,120,000 tokens total

CPU (single-thread):    50,000 tokens/sec
CPU (8-thread OpenMP):  336,842 tokens/sec
GPU (RTX 3060 CUDA):    1,969,230 tokens/sec

Speedup vs CPU: 39x

---

## Build

CPU-only:
cmake -B build -DTOKENBURST_ENABLE_CUDA=OFF
cmake --build build

GPU (requires NVIDIA + CUDA 11.8+):
cmake -B build -DTOKENBURST_ENABLE_CUDA=ON
cmake --build build

---

## Usage

./build/tokenburst "Hello, world!"
./build/tokenburst --file docs.txt
./build/tokenburst --file docs.txt --batch --gpu

Output (JSON):
{"doc_id": 0, "tokens": [15496, 11, 995, 0], "n_tokens": 4}

---

## Repo Structure

TokenBurst/
├── src/
│   ├── main.cpp
│   ├── tokenizer.cpp/.h
│   ├── vocab.cpp/.h
│   └── bench.cpp
├── cuda/
│   ├── kernels.cu/.cuh
│   └── memory.cu/.cuh
├── tests/
├── data/vocab.json
├── CMakeLists.txt
└── README.md

---

## Tech Stack

C++17 · CUDA 11.8+ · CMake 3.18+ · Catch2 · Google Benchmark

---

## Roadmap

v0.1 — CPU tokenizer (BPE, GPT-2 vocab, CLI)
v0.2 — CUDA kernels (current)
v0.3 — Streaming + HTTP API
v1.0 — Python bindings, Docker, benchmarks vs tiktoken

---

## License

Apache 2.0. See LICENSE.

---

## Author

Dha## Validation status — 2026-12-16

- The advertised throughput values and ~39× speedup have not been independently reproduced.
- The inspected encoder does not establish canonical GPT-2/tiktoken byte-level pre-tokenization and merge-rank compatibility.
- Unknown tokens now raise an explicit error instead of being silently dropped; full lossless encode/decode compatibility still requires golden tests against the target tokenizer specification.
- A CPU-only CMake build and one CTest target now run in GitHub Actions; the current CI run passed. CUDA compilation and GPU equivalence are not covered by this workflow.
- Do not use this implementation as a production tokenizer or treat the benchmark table as a performance guarantee.

Before making a compatibility or speed claim, publish the exact reference tokenizer, vocabulary, dataset, hardware, compiler flags, build mode, and reproducible benchmark command, then add golden token-ID tests and lossless Unicode tests.

---

ce claims remain unverified.

---

## Examples Used
- Tokenizing a short sentence into token IDs
- Processing a large document collection in batches
- Comparing CPU and GPU tokenization throughput

---

## Repository navigation

[Alphabetical file index](FILE_INDEX.md)
