// included by ggml-impl.h, inside its extern "C"
#pragma once

// GGML_OP_FLASH_ATTN_EXT with kv-stream (ggml_flash_attn_ext_set_kv_stream) and the log-sum-exp output
//   op_params: 0 scale, 1 max_bias, 2 logit_softcap, 3 prec, 4 n_kv_max, 5 indexed bias (upstream), 6 page size,
//              7-8 struct ggml_fa_kv_stream * (host), 9 page table row of the input, 10 n_pages,
//              11 flags (low 16 bits) and the number of waves (high 16 bits),
//              12-13 byte offset of the ring's V rows, 14-15 per-row log-sum-exp output (ggml_flash_attn_ext_set_lse)
//   src: 5 kv_rows, 6-7 indexed bias table and indices (upstream), 8-10 derived kq mask (rdna-boosts),
//        11 the kv-stream input (tag in row 0, page tables after), 12 the ring (K rows, then V rows)
#define GGML_FA_PARAM_PAGE_SIZE 6
#define GGML_FA_PARAM_KVS       7
#define GGML_FA_PARAM_PAGES_ROW 9
#define GGML_FA_PARAM_N_PAGES   10
#define GGML_FA_PARAM_KVS_FLAGS 11
#define GGML_FA_PARAM_RING_V    12
#define GGML_FA_PARAM_LSE       14
#define GGML_FA_SRC_KVS         GGML_FA_EXT_SRC_KV_STREAM
#define GGML_FA_SRC_RING        GGML_FA_EXT_SRC_KV_RING

static inline uint32_t ggml_flash_attn_ext_kvs_flags(const struct ggml_tensor * t) {
    return t->src[GGML_FA_SRC_KVS] ? (uint32_t) t->op_params[GGML_FA_PARAM_KVS_FLAGS] & 0xffff : 0;
}

// the ranges of pages the op attends one after the other (GGML_FA_KV_STREAM_WAVES), 0 without waves
static inline int32_t ggml_flash_attn_ext_n_waves(const struct ggml_tensor * t) {
    return t->src[GGML_FA_SRC_KVS] ? (int32_t) ((uint32_t) t->op_params[GGML_FA_PARAM_KVS_FLAGS] >> 16) : 0;
}

static inline const struct ggml_fa_kv_stream * ggml_flash_attn_ext_kvs(const struct ggml_tensor * t) {
    const struct ggml_fa_kv_stream * p = NULL;
    if (t->src[GGML_FA_SRC_KVS]) {
        memcpy(&p, t->op_params + GGML_FA_PARAM_KVS, sizeof(p));
    }
    return p;
}

// paged K/V (GGML_FA_KV_STREAM_PAGES)
static inline bool ggml_flash_attn_ext_is_paged(const struct ggml_tensor * t) {
    return (ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_PAGES) != 0;
}

// the step tag (row 0 of the kv-stream input), or NULL without SYNC and SPLIT
static inline const int32_t * ggml_flash_attn_ext_get_tag(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_kvs_flags(t) & (GGML_FA_KV_STREAM_SYNC | GGML_FA_KV_STREAM_SPLIT)
        ? (const int32_t *) t->src[GGML_FA_SRC_KVS]->data : NULL;
}

static inline const uint32_t * ggml_flash_attn_ext_get_ready(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_SYNC ? ggml_flash_attn_ext_kvs(t)->ready : NULL;
}

static inline uint32_t * ggml_flash_attn_ext_get_consumed(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_SYNC ? ggml_flash_attn_ext_kvs(t)->consumed : NULL;
}

static inline const struct ggml_fa_split * ggml_flash_attn_ext_get_split(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_SPLIT ? ggml_flash_attn_ext_kvs(t)->split : NULL;
}

static inline const struct ggml_fa_page_runs * ggml_flash_attn_ext_get_page_runs(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_RUNS ? ggml_flash_attn_ext_kvs(t)->runs : NULL;
}

static inline bool ggml_flash_attn_ext_selects(const struct ggml_tensor * t) {
    return (ggml_flash_attn_ext_kvs_flags(t) & GGML_FA_KV_STREAM_SELECT) != 0;
}

// the ring's K and V rows (same layout as K and V), NULL when not paged or without a ring
static inline const char * ggml_flash_attn_ext_get_ring_k(const struct ggml_tensor * t) {
    const struct ggml_tensor * ring = t->src[GGML_FA_SRC_RING];
    return ring && ggml_flash_attn_ext_is_paged(t) ? (const char *) ring->data : NULL;
}

static inline const char * ggml_flash_attn_ext_get_ring_v(const struct ggml_tensor * t) {
    const struct ggml_tensor * ring = t->src[GGML_FA_SRC_RING];
    int64_t offs;
    memcpy(&offs, t->op_params + GGML_FA_PARAM_RING_V, sizeof(offs));
    return ring && ggml_flash_attn_ext_is_paged(t) ? (const char *) ring->data + offs : NULL;
}

// the number of logical pages of paged K/V
static inline int64_t ggml_flash_attn_ext_n_pages(const struct ggml_tensor * t) {
    return t->op_params[GGML_FA_PARAM_N_PAGES];
}

// the attended K/V length of a GGML_OP_FLASH_ATTN_EXT: the logical rows when paged
static inline int64_t ggml_flash_attn_ext_n_kv(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_is_paged(t)
        ? ggml_flash_attn_ext_n_pages(t)*t->op_params[GGML_FA_PARAM_PAGE_SIZE] : t->src[1]->ne[1];
}

// the page table of a paged GGML_OP_FLASH_ATTN_EXT, in the kv-stream input's data
static inline const int32_t * ggml_flash_attn_ext_get_pages(const struct ggml_tensor * t) {
    const struct ggml_tensor * in = t->src[GGML_FA_SRC_KVS];
    return (const int32_t *) ((const char *) in->data + t->op_params[GGML_FA_PARAM_PAGES_ROW]*in->nb[1]);
}

// with waves, what follows the page table: the number of the op's first wave, then the end page of each range
static inline const int32_t * ggml_flash_attn_ext_get_waves(const struct ggml_tensor * t) {
    return ggml_flash_attn_ext_n_waves(t) > 0 ? ggml_flash_attn_ext_get_pages(t) + ggml_flash_attn_ext_n_pages(t) : NULL;
}
