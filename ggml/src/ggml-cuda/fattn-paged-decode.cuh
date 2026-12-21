#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Decode attention for Q8_0 K / Q4_0 or Q8_0 V, or Q4_0 K / Q4_0 V, with head size 256, GQA 6 (GQA 8: paged K/V only) and 1-8 query tokens (speculative verify) on RDNA4.
// Split-K flash decoding with WMMA and in-register dequantization; much faster than the stock vec/tile paths for
// quantized KV at these shapes. Used automatically where it applies; GGML_CUDA_DISABLE_PAGED_DECODE turns it off for
// contiguous K/V. Q4_0 K takes it for contiguous K/V only with GGML_CUDA_RDNA4_K_Q4_0=1. It is the only CUDA path for paged K/V (ggml_flash_attn_ext_set_kv_stream, PAGES).
bool ggml_cuda_fattn_paged_decode_enabled(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_paged_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
size_t ggml_cuda_fattn_paged_decode_alloc_size(int device, const ggml_tensor * dst); // dst and its split partials

// Prefill (more than 8 query tokens) over paged K/V with page runs (ggml_flash_attn_ext_set_kv_stream, RUNS): the stock
// kernels attend each contiguous part (runs cut to GGML_CUDA_PREFILL_CHUNK tokens, default 6144, where they are most
// efficient) and write its per-row log-sum-exp, and the parts are merged.
bool ggml_cuda_fattn_paged_prefill_enabled(int device, const ggml_tensor * dst);
size_t ggml_cuda_fattn_paged_prefill_alloc_size(int device, const ggml_tensor * dst); // dst and its scratch
void ggml_cuda_flash_attn_ext_paged_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Cross-queue sync (ggml_flash_attn_ext_set_kv_stream, SYNC) around the stock kernels: wait for the producer before them and
// release the data after them. No-ops without sync.
void ggml_cuda_fattn_sync_wait(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
void ggml_cuda_fattn_sync_release(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
