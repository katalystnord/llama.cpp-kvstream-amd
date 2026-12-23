// kv-stream: attaches paged K/V and the log-sum-exp output to a GGML_OP_FLASH_ATTN_EXT
#include "ggml.h"
#include "ggml-impl.h"

#include <string.h>

void ggml_flash_attn_ext_set_kv_stream(
        struct ggml_tensor             * a,
        struct ggml_tensor             * input,
        struct ggml_tensor             * ring,
        int64_t                          ring_v_offs,
        int32_t                          table,
        int32_t                          n_pages,
        int32_t                          page_size,
        const struct ggml_fa_kv_stream * kv,
        uint32_t                         flags) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(input->type == GGML_TYPE_I32 && ggml_is_contiguous(input) && input->ne[2] == 1 && input->ne[3] == 1);
    GGML_ASSERT(kv != NULL && flags != 0);
    GGML_ASSERT(!(flags & GGML_FA_KV_STREAM_RUNS) || (flags & GGML_FA_KV_STREAM_PAGES));
    if (flags & (GGML_FA_KV_STREAM_SYNC | GGML_FA_KV_STREAM_SPLIT)) {
        GGML_ASSERT(input->ne[0] >= ((flags & GGML_FA_KV_STREAM_SPLIT) ? 2 : 1));
    }
    if (flags & GGML_FA_KV_STREAM_SYNC) {
        GGML_ASSERT(kv->ready && kv->consumed);
    }
    if (flags & GGML_FA_KV_STREAM_SPLIT) {
        const struct ggml_fa_split * split = kv->split;
        GGML_ASSERT(split && split->q && split->q_ready && split->out && split->lse && split->out_ready);
    }
    if (flags & GGML_FA_KV_STREAM_RUNS) {
        GGML_ASSERT(kv->runs);
    }
    if (flags & GGML_FA_KV_STREAM_SELECT) {
        GGML_ASSERT((flags & GGML_FA_KV_STREAM_PAGES) && !(flags & (GGML_FA_KV_STREAM_RUNS | GGML_FA_KV_STREAM_SPLIT)));
        GGML_ASSERT(kv->weights && kv->weights_ready && input->ne[0] >= 3);
    }
    int32_t n_waves = 0;
    if (flags & GGML_FA_KV_STREAM_WAVES) {
        n_waves = kv->n_waves;
        GGML_ASSERT((flags & GGML_FA_KV_STREAM_PAGES) && ring);
        GGML_ASSERT(kv->wave_slots > 0 && (kv->wave_slots & (kv->wave_slots - 1)) == 0);
        GGML_ASSERT(n_waves > 0 && n_waves <= UINT16_MAX && (int64_t) n_pages + 1 + n_waves <= input->ne[0]);
    }

    if (flags & GGML_FA_KV_STREAM_PAGES) {
        GGML_ASSERT(table >= 1 && table < input->ne[1]);
        GGML_ASSERT(n_pages > 0 && n_pages <= input->ne[0]);
        GGML_ASSERT(page_size > 0);
        GGML_ASSERT(ring == NULL || (ring_v_offs >= 0 && (size_t) ring_v_offs < ggml_nbytes(ring)));
        GGML_ASSERT(a->src[5] == NULL && !ggml_flash_attn_ext_bias_is_indexed(a)); // not combined with kv_rows or the indexed bias

        const struct ggml_tensor * k    = a->src[1];
        const struct ggml_tensor * v    = a->src[2];
        const struct ggml_tensor * mask = a->src[3];

        GGML_ASSERT(k->ne[3] == 1 && v->ne[3] == 1);
        GGML_ASSERT(k->ne[1] % page_size == 0 && v->ne[1] == k->ne[1]);
        if (mask) {
            GGML_ASSERT(mask->ne[0] == (int64_t) n_pages*page_size);
        }
        // the derived mask is attached after this (ggml_flash_attn_ext_add_kq_derived checks it against n_pages*page_size)
        GGML_ASSERT(a->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS] == NULL);
        ggml_set_op_params_i32(a, GGML_FA_PARAM_PAGE_SIZE, page_size);
        ggml_set_op_params_i32(a, GGML_FA_PARAM_PAGES_ROW, table);
        ggml_set_op_params_i32(a, GGML_FA_PARAM_N_PAGES,   n_pages);
        memcpy(a->op_params + GGML_FA_PARAM_RING_V, &ring_v_offs, sizeof(ring_v_offs));
        a->src[GGML_FA_SRC_RING] = ring;
    }

    memcpy(a->op_params + GGML_FA_PARAM_KVS, &kv, sizeof(kv));
    ggml_set_op_params_i32(a, GGML_FA_PARAM_KVS_FLAGS, (int32_t) (flags | (uint32_t) n_waves << 16));

    a->src[GGML_FA_SRC_KVS] = input;
}

void ggml_flash_attn_ext_set_lse(
        struct ggml_tensor * a,
        float              * lse) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    memcpy(a->op_params + GGML_FA_PARAM_LSE, &lse, sizeof(lse));
}
