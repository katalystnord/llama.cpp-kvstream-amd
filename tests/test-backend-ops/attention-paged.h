// kv-stream: tests of GGML_OP_FLASH_ATTN_EXT over paged K/V. A piece of attention.cpp, included there once.
#pragma once

// GGML_OP_FLASH_ATTN_EXT over paged K/V (ggml_flash_attn_ext_set_kv_stream): a pool laid out like the KV cache (all
// heads of a token in one row) holds the logical pages in shuffled order next to unused pages; with ring_every > 0, every
// ring_every-th logical page (starting with page 0) is in a ring instead, in reverse order behind an unused page (one
// byte tensor, K rows then V rows, as llama's slots). The table is row 1 of the input, row 0 (the tags) is garbage. mask_cols > 0 gives a mask of the last mask_cols columns (the rest visible);
// paged = false attends contiguous K/V of kv rows instead (no table).
struct test_flash_attn_ext_paged : public test_case {
    static constexpr int64_t page = 256;
    // page runs only above this many query tokens, as llama attaches them (llama_kv_stream::decode_max_tokens)
    static constexpr int64_t decode_max_tokens = 96;

    const int64_t hs;
    const int64_t nh;
    const int64_t nr;
    const int64_t kv;
    const int64_t nb;
    const ggml_type type_K;
    const ggml_type type_V;
    const int ring_every;
    const bool shuffle; // pool pages in random order, else in logical order (the layout of a recency window)
    const int64_t mask_cols;
    const bool paged;
    const bool derived; // their derived kq mask (cell positions, per-token visible ranges) instead of the f16 mask

    std::string vars() override {
        std::string res = VARS_TO_STR9(hs, nh, nr, kv, nb, type_K, type_V, ring_every, shuffle);
        if (mask_cols) {
            res += "," + VAR_TO_STR(mask_cols);
        }
        if (!paged) {
            res += "," + VAR_TO_STR(paged);
        }
        if (derived) {
            res += "," + VAR_TO_STR(derived);
        }
        return res;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * nh*nr * nb * (2*hs) * kv;
    }

    test_flash_attn_ext_paged(int64_t hs = 256, int64_t nh = 4, int64_t nr = 6, int64_t kv = 1024, int64_t nb = 1,
            ggml_type type_K = GGML_TYPE_Q8_0, ggml_type type_V = GGML_TYPE_Q4_0, int ring_every = 0, bool shuffle = true,
            int64_t mask_cols = 0, bool paged = true, bool derived = false)
        : hs(hs), nh(nh), nr(nr), kv(kv), nb(nb), type_K(type_K), type_V(type_V), ring_every(ring_every), shuffle(shuffle),
          mask_cols(mask_cols), paged(paged), derived(derived) {}

    int64_t n_pages() const { return kv / page; }
    int64_t pool_rows() const { return (n_pages() + 3) * page; }
    int64_t n_ring() const { return ring_every ? (n_pages() + ring_every - 1) / ring_every : 0; }

    // the page table, and its runs for prefill (more than decode_max_tokens query tokens)
    std::vector<int32_t> table() const {
        std::vector<int32_t> slots(pool_rows() / page);
        std::iota(slots.begin(), slots.end(), 0);
        if (shuffle) {
            std::shuffle(slots.begin(), slots.end(), std::mt19937(1234));
        }
        std::vector<int32_t> res(n_pages());
        for (int64_t i = 0; i < n_pages(); ++i) {
            res[i] = ring_every && i % ring_every == 0 ? -1 - (int32_t) (n_ring() - i / ring_every) : slots[i];
        }
        return res;
    }

    std::vector<ggml_fa_page_run> run_list;
    ggml_fa_page_runs             runs = {};
    ggml_fa_kv_stream             kvs  = {};

    int64_t ring_rows() const { return (n_ring() + 1) * page; }
    size_t  ring_size_k() const { return ggml_row_size(type_K, hs*nh) * ring_rows(); }
    size_t  ring_size_v() const { return ggml_row_size(type_V, hs*nh) * ring_rows(); }
    int64_t ring_v_offs() const { return (int64_t) GGML_PAD(ring_size_k(), 256); }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(kv % page == 0);

        auto heads = [&](ggml_type type, int64_t rows, const char * name) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, type, hs*nh, rows);
            ggml_set_name(t, name);
            return ggml_view_4d(ctx, t, hs, rows, nh, 1, t->nb[1], ggml_row_size(type, hs), ggml_nbytes(t), 0);
        };

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*nr, 1);
        ggml_set_name(q, "q");

        ggml_tensor * k = heads(type_K, paged ? pool_rows() : kv, "k_pool");
        ggml_tensor * v = heads(type_V, paged ? pool_rows() : kv, "v_pool");

        ggml_tensor * ring = nullptr;
        if (paged && ring_every) {
            ring = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, ring_v_offs() + (int64_t) ring_size_v());
            ggml_set_name(ring, "ring");
        }

        ggml_tensor * m = nullptr;
        if (!derived) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, mask_cols ? mask_cols : kv, nb, 1, 1);
            ggml_set_name(m, "m");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        uint32_t flags = GGML_FA_KV_STREAM_PAGES;
        if (paged && nb > decode_max_tokens) {
            const std::vector<int32_t> tab = table();
            run_list.clear();
            for (int32_t p = 0; p < (int32_t) n_pages(); ++p) {
                const int32_t pool = tab[p] >= 0;
                const int32_t pos  = pool ? tab[p] : -1 - tab[p];
                if (!run_list.empty() && run_list.back().pool == pool && run_list.back().pos + run_list.back().n == pos) {
                    run_list.back().n++;
                } else {
                    run_list.push_back({ p, pos, 1, pool });
                }
            }
            runs = { (int32_t) run_list.size(), run_list.data() };
            kvs.runs = &runs;
            flags |= GGML_FA_KV_STREAM_RUNS;
        }
        if (paged) {
            ggml_tensor * pages = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, std::max<int64_t>(n_pages(), 2), 2);
            ggml_set_name(pages, "pages");
            ggml_flash_attn_ext_set_kv_stream(out, pages, ring, ring ? ring_v_offs() : 0, 1, (int32_t) n_pages(), page,
                    &kvs, flags);
        }
        if (derived) {
            // after set_kv_stream, as llama attaches it: cell_pos covers the logical columns
            ggml_tensor * cell_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv);
            ggml_tensor * tok_lo   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb);
            ggml_tensor * tok_hi   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb);
            ggml_set_name(cell_pos, "cell_pos");
            ggml_set_name(tok_lo, "tok_lo");
            ggml_set_name(tok_hi, "tok_hi");
            ggml_flash_attn_ext_add_kq_derived(out, cell_pos, tok_lo, tok_hi);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "pages") == 0) {
                std::vector<int32_t> data(ggml_nelements(t), INT32_MAX);
                const std::vector<int32_t> tab = table();
                std::copy(tab.begin(), tab.end(), data.begin() + t->ne[0]);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "ring") == 0) {
                // quantized random K rows from byte 0 and V rows from ring_v_offs(), the gap zero
                std::vector<uint8_t> bytes(ggml_nbytes(t), 0);
                std::vector<float>   f(hs*nh*ring_rows());
                std::mt19937 rng(4321);
                std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
                for (float & x : f) { x = dist(rng); }
                ggml_quantize_chunk(type_K, f.data(), bytes.data(), 0, ring_rows(), hs*nh, nullptr);
                for (float & x : f) { x = dist(rng); }
                ggml_quantize_chunk(type_V, f.data(), bytes.data() + ring_v_offs(), 0, ring_rows(), hs*nh, nullptr);
                ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (strcmp(t->name, "cell_pos") == 0) {
                // cell j holds position j; every 37th cell is empty or another sequence's (INT32_MIN, never visible)
                std::vector<int32_t> data(kv);
                for (int64_t j = 0; j < kv; ++j) {
                    data[j] = j % 37 == 5 ? INT32_MIN : (int32_t) j;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "tok_lo") == 0 || strcmp(t->name, "tok_hi") == 0) {
                // the batch's tokens are the last nb positions, causal; every third token sees only the last 3/4 of
                // the cells (a raised visibility floor, as a sliding window gives)
                const bool is_lo = strcmp(t->name, "tok_lo") == 0;
                std::vector<int32_t> data(nb);
                for (int64_t i = 0; i < nb; ++i) {
                    data[i] = is_lo ? (i % 3 == 0 ? (int32_t) (kv/4) : 0) : (int32_t) (kv - nb + i);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static void add_eval_cases_attention_paged(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // The paged decode kernel's cases run for Q8_0 K with Q4_0 V (the fork's original) or Q8_0 V, and Q4_0 K with Q4_0 V.
    for (auto [type_K, type_V] : std::vector<std::pair<ggml_type, ggml_type>>{ { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 }, }) {
        // Decode shapes of the RDNA4 paged decode kernel (4 KV heads x GQA 6, head 256, 1-8 query tokens).
        for (int kv : { 256, 1000, 8192, 32768, }) {
            for (int nb : { 1, 2, 3, 4, 5, 6, 8, }) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_K, type_V));
            }
        }
        // larger batches (n-gram drafts, short prompts, prefill): the decode kernel's row tiles for paged K/V up to 96 query
        // tokens, the chunked paged prefill above
        for (int kv : { 1024, 8192, }) {
            for (int nb : { 7, 9, 17, 33, 65, 96, 97, 512, }) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_K, type_V));
                test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, kv, nb, type_K, type_V, 3));
            }
        }
        // narrow masks (the last mask_cols columns; llama's compact causal mask): paged and contiguous K/V, decode, row-tile
        // and prefill shapes, aligned and unaligned widths, the start column at a chunked prefill part boundary (6144)
        for (int kv : { 1024, 8192, 32768, }) {
            for (int nb : { 1, 4, 8, 17, 96, 97, 512, }) {
                if (kv == 32768 && nb > 96) {
                    continue;
                }
                for (int64_t cols : { (int64_t) GGML_PAD(nb + 255, 256), (int64_t) 300, }) {
                    for (bool paged : { true, false, }) {
                        test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, kv, nb, type_K, type_V, paged ? 3 : 0, true, cols, paged));
                    }
                }
            }
        }
        for (bool paged : { true, false, }) {
            test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, 8192, 512, type_K, type_V, paged ? 3 : 0, true, 2048, paged));
        }
        // their derived kq mask (llama uses it for batches over 8 tokens): paged with ring pages and contiguous, the decode
        // kernel's row tiles and the chunked prefill (8192 keys: two parts of the 6144-key chunk)
        for (int kv : { 1024, 8192, }) {
            for (int nb : { 9, 17, 96, 97, 512, }) {
                for (bool paged : { true, false, }) {
                    test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, kv, nb, type_K, type_V, paged ? 3 : 0, true, 0, paged, true));
                }
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, 32768, 33, type_K, type_V, 3, true, 0, true, true));
        for (int kv : { 256, 1024, 8192, 32768, }) {
            for (int nb : { 1, 2, 3, 4, 5, 6, 8, }) {
                for (int ring_every : { 0, 1, 3, }) {
                    test_cases.emplace_back(new test_flash_attn_ext_paged(256, 4, 6, kv, nb, type_K, type_V, ring_every));
                }
            }
        }
        // GQA 8 (Qwen3.6, Qwen4: 16 query heads over 2 KV heads), paged K/V only: decode, ring pages, row tiles, narrow
        // and derived masks
        for (int kv : { 256, 1024, 8192, 32768, }) {
            for (int nb : { 1, 2, 3, 4, 5, 6, 8, }) {
                for (int ring_every : { 0, 3, }) {
                    test_cases.emplace_back(new test_flash_attn_ext_paged(256, 2, 8, kv, nb, type_K, type_V, ring_every));
                }
            }
        }
        for (int kv : { 1024, 8192, }) {
            for (int nb : { 9, 17, 33, 96, }) {
                test_cases.emplace_back(new test_flash_attn_ext_paged(256, 2, 8, kv, nb, type_K, type_V, 3));
                test_cases.emplace_back(new test_flash_attn_ext_paged(256, 2, 8, kv, nb, type_K, type_V, 3, true, 0, true, true));
            }
            for (int nb : { 1, 4, 8, 17, }) {
                test_cases.emplace_back(new test_flash_attn_ext_paged(256, 2, 8, kv, nb, type_K, type_V, 3, true, 300, true));
            }
        }
    }
}
