// cuda/kernels.cu
//
// Burst — CUDA kernels for tokenizer acceleration.
// Vocab lookup: parallel embedding retrieval.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------------------
// Kernel 1: Vocab Lookup
// ---------------------------------------------------------------------------
// Each thread handles one token's embedding lookup.
// Out-of-range word IDs produce a zeroed embedding row.

__global__ void vocab_lookup_kernel(
    const int* __restrict__ word_ids,
    const float* __restrict__ vocab_emb,
    float* __restrict__ output,
    int n_tokens,
    int vocab_size,
    int dim
) {
    // Global thread index
    const int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (token_idx >= n_tokens) return;

    const size_t dim_u = static_cast<size_t>(dim);
    float* dst = output + static_cast<size_t>(token_idx) * dim_u;

    const int word_id = word_ids[token_idx];
    if (word_id < 0 || word_id >= vocab_size) {
        for (int i = 0; i < dim; ++i) {
            dst[i] = 0.0f;
        }
        return;
    }

    const float* src = vocab_emb + static_cast<size_t>(word_id) * dim_u;

    // Vectorized copy — 4 floats per instruction only when both pointers are 16-byte aligned
    const bool aligned =
        (dim % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 0xFu) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 0xFu) == 0u);

    if (aligned) {
        const int vec_dim = dim / 4;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = 0; i < vec_dim; ++i) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = 0; i < dim; ++i) {
            dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Host wrapper
// ---------------------------------------------------------------------------

#define TOKENBURST_CUDA_CHECK(call)                                          \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err__));                              \
            goto cleanup;                                                    \
        }                                                                    \
    } while (0)

extern "C" void vocab_lookup(
    const int* h_word_ids,
    const float* h_vocab_emb,
    float* h_output,
    int n_tokens,
    int vocab_size,
    int dim
) {
    if (n_tokens == 0) {
        return;
    }
    if (!h_word_ids || !h_vocab_emb || !h_output ||
        n_tokens < 0 || vocab_size <= 0 || dim <= 0) {
        fprintf(stderr, "vocab_lookup: invalid arguments\n");
        return;
    }

    // Device pointers
    int* d_word_ids = nullptr;
    float* d_vocab_emb = nullptr;
    float* d_output = nullptr;

    const size_t bytes_ids = static_cast<size_t>(n_tokens) * sizeof(int);
    const size_t bytes_vocab =
        static_cast<size_t>(vocab_size) * static_cast<size_t>(dim) * sizeof(float);
    const size_t bytes_output =
        static_cast<size_t>(n_tokens) * static_cast<size_t>(dim) * sizeof(float);

    // Allocate device memory
    TOKENBURST_CUDA_CHECK(cudaMalloc(&d_word_ids, bytes_ids));
    TOKENBURST_CUDA_CHECK(cudaMalloc(&d_vocab_emb, bytes_vocab));
    TOKENBURST_CUDA_CHECK(cudaMalloc(&d_output, bytes_output));

    // Copy input to device
    TOKENBURST_CUDA_CHECK(
        cudaMemcpy(d_word_ids, h_word_ids, bytes_ids, cudaMemcpyHostToDevice));
    TOKENBURST_CUDA_CHECK(
        cudaMemcpy(d_vocab_emb, h_vocab_emb, bytes_vocab, cudaMemcpyHostToDevice));

    // Launch kernel
    {
        const int threads_per_block = 256;
        const int blocks = (n_tokens + threads_per_block - 1) / threads_per_block;

        vocab_lookup_kernel<<<blocks, threads_per_block>>>(
            d_word_ids, d_vocab_emb, d_output, n_tokens, vocab_size, dim
        );
    }

    TOKENBURST_CUDA_CHECK(cudaGetLastError());

    // Wait for GPU
    TOKENBURST_CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back
    TOKENBURST_CUDA_CHECK(
        cudaMemcpy(h_output, d_output, bytes_output, cudaMemcpyDeviceToHost));

cleanup:
    // Free device memory
    cudaFree(d_word_ids);
    cudaFree(d_vocab_emb);
    cudaFree(d_output);
}

#undef TOKENBURST_CUDA_CHECK

// ---------------------------------------------------------------------------
// Simple test (standalone — run with: nvcc -DCUDA_TEST_MAIN kernels.cu -o test && ./test)
// ---------------------------------------------------------------------------

#ifdef CUDA_TEST_MAIN

static bool run_lookup_case(int n_tokens, int vocab_size, int dim) {
    int* h_word_ids = static_cast<int*>(malloc(static_cast<size_t>(n_tokens) * sizeof(int)));
    float* h_vocab = static_cast<float*>(
        malloc(static_cast<size_t>(vocab_size) * static_cast<size_t>(dim) * sizeof(float)));
    float* h_out = static_cast<float*>(
        malloc(static_cast<size_t>(n_tokens) * static_cast<size_t>(dim) * sizeof(float)));

    if (!h_word_ids || !h_vocab || !h_out) {
        fprintf(stderr, "Host allocation failed\n");
        free(h_word_ids);
        free(h_vocab);
        free(h_out);
        return false;
    }

    for (int i = 0; i < n_tokens; ++i) {
        h_word_ids[i] = (i == n_tokens - 1) ? -1 : (i % vocab_size);
    }
    for (size_t i = 0; i < static_cast<size_t>(vocab_size) * static_cast<size_t>(dim); ++i) {
        h_vocab[i] = static_cast<float>(i);
    }

    vocab_lookup(h_word_ids, h_vocab, h_out, n_tokens, vocab_size, dim);

    bool ok = true;
    for (int i = 0; i < n_tokens; ++i) {
        const int wid = h_word_ids[i];
        for (int d = 0; d < dim; ++d) {
            const float expected =
                (wid >= 0 && wid < vocab_size)
                    ? h_vocab[static_cast<size_t>(wid) * static_cast<size_t>(dim) +
                              static_cast<size_t>(d)]
                    : 0.0f;
            const float actual =
                h_out[static_cast<size_t>(i) * static_cast<size_t>(dim) +
                      static_cast<size_t>(d)];
            if (actual != expected) {
                printf("MISMATCH (dim=%d) at token %d dim %d\n", dim, i, d);
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }

    free(h_word_ids);
    free(h_vocab);
    free(h_out);
    return ok;
}

int main() {
    bool ok = run_lookup_case(1000, 100, 64) && run_lookup_case(128, 32, 65);
    if (ok) printf("PASS: vocab_lookup kernel works correctly\n");
    return ok ? 0 : 1;
}

#endif
