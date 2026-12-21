#pragma once

#include "common.cuh"
#include "common-context.cuh"

// Prefill flash attention for head size 256 with 6 query heads per KV head (Qwen3.5 / Qwen3.8 dense) on RDNA4 WMMA,
// over q8_0 K and q8_0 or q4_0 V, or q4_0 K and q4_0 V, read directly. See fattn-prefill-rdna4.cu. Default ON for RDNA4
// (q4_0 K on contiguous K/V only with GGML_CUDA_RDNA4_K_Q4_0=1); GGML_CUDA_PP_ATTN=0 is the kill switch.

// true when ggml_cuda_flash_attn_ext_prefill_rdna4 takes this op
bool ggml_cuda_flash_attn_ext_prefill_rdna4_applies(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_prefill_rdna4(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// One part of a split attention, for callers that walk K/V themselves (the kv-stream paged prefill): attends n_q query
// tokens over n_kv keys (at most GGML_CUDA_PREFILL_CHUNK, which bounds the f16 accumulator) and merges the result into
// dst by the per-row log-sum-exp kept in lse (n_q * n_q_heads floats, base 2, private to this kernel). first = true
// for the first part of a row set: it writes instead of merging. Q f32 [256, n_q_heads, n_q], K q8_0 with V q8_0 or
// q4_0, or K q4_0 with V q4_0,
// rows and strides 16-byte aligned, mask f16 [n_q rows] of the keys from mask_start on (those before are
// visible) or nullptr; or the derived mask instead (cell_pos for this part's keys, tok_lo / tok_hi per query token, as
// ggml_flash_attn_ext_add_kq_derived; mask then nullptr); dst laid out as FLASH_ATTN_EXT's.
void ggml_cuda_pp_attn_part(cudaStream_t stream, ggml_type type_K, ggml_type type_V,
        const char * Q, int64_t q_nb1, int64_t q_nb2,
        const char * K, int64_t k_nb1, int64_t k_nb2,
        const char * V, int64_t v_nb1, int64_t v_nb2,
        const char * mask, int64_t mask_nb1, int mask_start,
        const int * cell_pos, const int * tok_lo, const int * tok_hi,
        float * dst, float * lse, bool first, int n_q, int n_kv, int n_q_heads, int n_kv_heads, float scale);
