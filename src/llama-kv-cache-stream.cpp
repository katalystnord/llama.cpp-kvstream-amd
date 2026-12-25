// kv-stream (--kv-stream): the members of llama_kv_cache that serve KV streaming. The pages themselves are in
// llama-kv-stream.cpp; llama-kv-cache.cpp only calls in here.
#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

// checks the cache's shape; returns the pages the budget holds, 0 without streaming
uint32_t llama_kv_cache::kv_stream_plan(size_t stream_resident_size, size_t stream_resident_size_decode, uint32_t kv_size,
        ggml_type type_k, ggml_type type_v, uint32_t n_layer, const layer_filter_cb & filter, bool unsupported,
        uint32_t & n_slots_decode) const {
    if (stream_resident_size == 0) {
        return 0;
    }
    // KV streaming and the window / attendance pool are alternatives (also refused at context creation; this catches
    // the window's LLAMA_KV_RESIDENT_CELLS alias)
    if (stream_resident_size > 0 && (kv_resident_cells != 0 || kv_pool_page != 0 || kv_region)) {
        throw std::runtime_error("KV streaming cannot be combined with a KV window or attendance pool");
    }
    if (n_stream != 1 || v_trans || unsupported) {
        throw std::runtime_error("KV streaming requires Flash Attention, one sequence (or a unified cache) and a cache "
                                 "with plain attention layers");
    }
    // the paged decode kernel (ggml-cuda/fattn-paged-decode) is the only fast path for paged K/V; its instances:
    // q8_0 K with q4_0 or q8_0 V, q4_0 K with q4_0 V
    const bool kv_types_ok = (type_k == GGML_TYPE_Q8_0 && (type_v == GGML_TYPE_Q4_0 || type_v == GGML_TYPE_Q8_0)) ||
                             (type_k == GGML_TYPE_Q4_0 && type_v == GGML_TYPE_Q4_0);
    if (!kv_types_ok) {
        throw std::runtime_error("KV streaming requires a q8_0 K cache with a q4_0 or q8_0 V cache, or a q4_0 K "
                                 "cache with a q4_0 V cache");
    }

    size_t bytes_per_cell = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        if (hparams.has_kv(il) && (!filter || filter(il))) {
            if (hparams.n_embd_head_k(il) != 256 || hparams.n_embd_head_v(il) != 256) {
                throw std::runtime_error("KV streaming requires a head size of 256");
            }
            bytes_per_cell += ggml_row_size(type_k, hparams.n_embd_k_gqa(il)) + ggml_row_size(type_v, hparams.n_embd_v_gqa(il));
        }
    }

    const uint32_t n_pages = (kv_size + llama_kv_stream::page_size - 1)/llama_kv_stream::page_size;

    // the pages a ubatch writes have to be resident (8 pages hold any ubatch up to 1536 tokens)
    const uint32_t n_slots = std::min(n_pages, llama_kv_stream::slots_for(stream_resident_size, bytes_per_cell));
    if (n_slots < std::min(n_pages, 8u)) {
        throw std::runtime_error(format("KV streaming: the resident budget holds %u pages, at least 8 are needed", n_slots));
    }
    n_slots_decode = llama_kv_stream::slots_for(stream_resident_size_decode, bytes_per_cell);
    return n_slots;
}

void llama_kv_cache::kv_stream_zero_cells(const slot_info & sinfo, uint32_t strm) {
    const uint32_t cell_count = sinfo.size();
    for (const auto & layer : layers) {
        const int32_t ikv = &layer - layers.data();
        for (const bool is_v : { false, true }) {
            const ggml_tensor * t = is_v ? layer.v_stream[strm] : layer.k_stream[strm];
            if (!t) {
                continue;
            }
            const uint32_t n_embd = is_v ? hparams.n_embd_v_gqa(layer.il) : hparams.n_embd_k_gqa(layer.il);
            const ggml_type type  = t->type;
            std::vector<uint8_t> zeros;
            for (uint32_t i = 0; i < cell_count; ) {
                const uint32_t c0 = sinfo.idxs[0][i];
                uint32_t n = 1;
                while (i + n < cell_count && sinfo.idxs[0][i + n] == c0 + n) {
                    ++n;
                }
                zeros.assign((size_t) n*ggml_row_size(type, n_embd), 0);
                stream->set_rows(ikv, is_v, c0, c0 + n, zeros.data());
                i += n;
            }
        }
    }
}

ggml_tensor * llama_kv_cache::build_input_kv_pages(ggml_context * ctx, uint32_t n_kv) const {
    if (!stream) {
        return nullptr;
    }

    // the step tags in row 0, then one page table per layer, without the pages the CPU attends (split attention); see
    // llama_kv_stream::set_input
    // (and with waves the ranges of the waves after each table)
    const int64_t n_pages = (int64_t) n_kv/llama_kv_stream::page_size - stream->split_pages() +
        (stream->n_waves() > 0 ? 1 + stream->n_waves() : 0);
    ggml_tensor * res = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, std::max<int64_t>(n_pages, 3), 1 + layers.size());
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kv_stream");

    return res;
}

// a decode resize sizes the slots for the pages in use plus this many, and resizes again when the context outgrows them
static constexpr uint32_t kv_stream_headroom_pages = 16;

static uint32_t kv_stream_pages(uint32_t n_cells) {
    return (n_cells + llama_kv_stream::page_size - 1)/llama_kv_stream::page_size;
}

uint32_t llama_kv_cache::kv_stream_pages_next(uint32_t n_tokens) const {
    // the batch goes after the used cells, or after the head if find_slot starts past them; get_n_kv pads the result
    // (by 256, LLAMA_KV_N_PAD_MIN or, for prefill, n_pad_prefill: the largest bounds it)
    static const uint32_t n_pad_min = [] { const char * e = getenv("LLAMA_KV_N_PAD_MIN"); return e ? (uint32_t) atoi(e) : 256u; }();
    const uint32_t n_cells   = std::max(v_cells[0].used_max_p1(), v_heads[0]) + n_tokens;
    const uint32_t n_pad_cur = std::max({ 256u, n_pad_min, n_pad_prefill });
    return std::min(kv_stream_pages(get_size()), kv_stream_pages(GGML_PAD(n_cells, n_pad_cur)));
}

bool llama_kv_cache::resize_kv_stream(size_t resident_size, bool decode, uint32_t n_tokens) {
    if (!stream) {
        return false;
    }

    size_t bytes_per_cell = 0;
    for (const auto & layer : layers) {
        bytes_per_cell += ggml_row_size(layer.k->type, layer.k->ne[0]) + ggml_row_size(layer.v->type, layer.v->ne[0]);
    }
    const uint32_t n_pages = kv_stream_pages(get_size());

    uint32_t n_slots = std::min(n_pages, llama_kv_stream::slots_for(resident_size, bytes_per_cell));
    uint32_t n_ring  = 0; // the default: every page that is not resident
    if (decode && stream->has_waves()) {
        // the budget holds the pool and the ring, whose size does not depend on what streams
        const size_t page_pool = bytes_per_cell*llama_kv_stream::page_size;
        n_slots = resident_size > stream->ring_size() ?
            (uint32_t) std::min<size_t>(n_pages, (resident_size - stream->ring_size())/page_pool) : 0;
    } else if (decode && stream->ring_packed()) {
        // the budget holds the pool and the slots; the slots hold what streams for n_need attended pages: P pool pages
        // and n_need - P ring pages take P*page_pool + (n_need - P)*page_ring bytes
        const uint32_t n_need    = std::min(n_pages, kv_stream_pages_next(n_tokens) + kv_stream_headroom_pages);
        const size_t   page_pool = bytes_per_cell*llama_kv_stream::page_size;
        const size_t   page_ring = stream->ring_page_size();
        // n_need - 1 pool pages and a ring of one hold them all; with less the ring takes at least 2
        if (resident_size >= (size_t) (n_need - 1)*page_pool + page_ring) {
            n_slots = std::min(n_pages, (uint32_t) ((resident_size - page_ring)/page_pool));
            n_ring  = 1;
        } else if (resident_size > (size_t) n_need*page_ring) {
            n_slots = (uint32_t) ((resident_size - (size_t) n_need*page_ring)/(page_pool - page_ring));
            n_ring  = n_need - n_slots;
        } else {
            n_slots = 0;
        }
    }
    if (n_slots == stream->n_pool() && (stream->has_waves() || (n_ring == 0 ? stream->n_ring() + n_slots >= n_pages : stream->n_ring() == n_ring))) {
        return true;
    }
    if (n_slots < std::min(n_pages, 8u)) {
        LLAMA_LOG_ERROR("%s: %zu bytes hold %u pages, at least 8 are needed\n", __func__, resident_size, n_slots);
        return false;
    }

    const int64_t t_start_us = ggml_time_us();

    // write the resident pages back and free the pool and the slots before allocating the new ones, so that the old
    // and new never coexist
    const size_t free_before = llama_kv_stream_dev_free(stream->device());
    size_t       n_freed     = stream->slots_size();
    for (auto & [ctx, buf] : ctxs_bufs) {
        n_freed += buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
    }
    stream->release_pool();

    for (auto & [ctx, buf] : ctxs_bufs) {
        buf.reset();
    }
    llama_kv_stream_wait_freed(stream->device(), free_before, n_freed);

    const int64_t n_rows = (int64_t) n_slots*llama_kv_stream::page_size;
    const auto reshape = [&](int64_t rows) {
        const auto set = [&](ggml_tensor * t) {
            if (!t) {
                return;
            }
            t->ne[1] = rows;
            t->nb[2] = t->nb[1]*t->ne[1];
            t->nb[3] = t->nb[2]*t->ne[2];
            t->data   = nullptr;
            t->buffer = nullptr;
        };
        for (auto & layer : layers) {
            set(layer.k);
            set(layer.v);
            for (auto * t : layer.k_stream) {
                set(t);
            }
            for (auto * t : layer.v_stream) {
                set(t);
            }
        }
    };
    reshape(n_rows);

    bool ok = true;
    for (size_t i = 0; i < ctxs_bufs.bufs.size() && ok; ++i) {
        auto & [ctx, buf] = ctxs_bufs.bufs[i];
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ctxs_bufts[i]));
        if (buf) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        ok = buf != nullptr;
    }
    if (ok) {
        try {
            stream->set_pool(n_slots, n_ring);
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
            ok = false;
        }
    }

    // the budget is the user's: when it does not fit, say so and leave the cache without a pool (every page is in the
    // host store), for the caller to report and to try again before the next batch
    if (!ok) {
        for (auto & [ctx, buf] : ctxs_bufs) {
            buf.reset();
        }
        reshape(n_rows);
        stream->drop_pool();

        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(stream->device(), &free, &total);
        const double MiB = 1024.0*1024.0;
        const char * phase = decode ? "decode" : "prefill";
        LLAMA_LOG_ERROR("%s: KV streaming: the %s pool of %u pages (%.0f MiB of the %.0f MiB %s KV budget) does not fit: "
                "%s has %.0f MiB free of %.0f MiB. Lower the %s KV budget, or free VRAM that other processes hold. The KV "
                "cache stays in host memory, and the next batch tries again.\n", __func__, phase, n_slots,
                (double) n_slots*bytes_per_cell*llama_kv_stream::page_size/MiB, resident_size/MiB, phase,
                ggml_backend_dev_name(stream->device()), free/MiB, total/MiB, phase);
        return false;
    }

    LLAMA_LOG_DEBUG("%s: pool resized to %u pages, slots to %u pages, in %.1f ms\n", __func__, n_slots, stream->n_ring(),
            (ggml_time_us() - t_start_us)/1000.0);
    return true;
}

bool llama_kv_cache::kv_stream_needs_resize(uint32_t n_tokens) const {
    if (!stream || !stream->ring_packed() || stream->has_waves()) {
        return false;
    }
    // at most every attended page that is not resident streams
    return kv_stream_pages_next(n_tokens) > stream->n_pool() + stream->n_ring();
}

void llama_kv_cache::kv_stream_prepare(const slot_info & sinfo, uint32_t n_kv, const llama_ubatch & ubatch) {
    const auto & cells = v_cells[0];

    llama_pos pos_min = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        pos_min = std::min(pos_min, ubatch.pos[i]);
    }

    stream->prepare(sinfo.idxs[0], n_kv, [&](uint32_t page) {
        const uint32_t c0 = page*llama_kv_stream::page_size;
        const uint32_t c1 = std::min(c0 + llama_kv_stream::page_size, cells.size());
        for (uint32_t c = c0; c < c1; ++c) {
            if (cells.is_empty(c) || cells.pos_get(c) > pos_min) {
                return false;
            }
            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                if (!cells.seq_has(c, ubatch.seq_id_unq[s])) {
                    return false;
                }
            }
        }
        return c1 == c0 + llama_kv_stream::page_size;
    }, [&](uint32_t page) {
        // the mask hides the cells of other sequences (and later positions, which are not worth a look)
        const uint32_t c0 = page*llama_kv_stream::page_size;
        const uint32_t c1 = std::min(c0 + llama_kv_stream::page_size, cells.size());
        for (uint32_t c = c0; c < c1; ++c) {
            if (cells.is_empty(c)) {
                continue;
            }
            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                if (cells.seq_has(c, ubatch.seq_id_unq[s])) {
                    return true;
                }
            }
        }
        return false;
    });
}

void llama_kv_cache::set_input_kv_pages(ggml_tensor * dst, uint32_t n_kv) const {
    stream->set_input(dst, n_kv);
}

llama_kv_stream_attn llama_kv_cache::get_kv_stream_attn(ggml_context * ctx, ggml_cgraph * gf, int32_t il, uint32_t n_kv,
        uint32_t n_tokens, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    llama_kv_stream_attn res;

    ggml_tensor * sk = stream->slot_k(ikv);
    ggml_tensor * sv = stream->slot_v(ikv);

    // pages that stream are copied into the layer's device slot, beside the graph
    res.fa = stream->fa_kv_stream(ikv);
    if (stream->synced()) {
        res.flags |= GGML_FA_KV_STREAM_SYNC;
    }

    // the paged decode kernel takes up to decode_max_tokens query tokens (decode and speculative verification), and
    // prefill if it can
    if (n_tokens <= llama_kv_stream::decode_max_tokens || stream->paged_prefill()) {
        res.k = get_k(ctx, il, n_kv, sinfo);
        res.v = get_v(ctx, il, n_kv, sinfo);
        // row 0 of the input holds the step tags
        res.table   = 1 + ikv;
        res.n_pages = (int32_t) (n_kv/llama_kv_stream::page_size - stream->split_pages());
        res.flags  |= GGML_FA_KV_STREAM_PAGES;
        if (n_tokens > llama_kv_stream::decode_max_tokens) {
            res.flags |= GGML_FA_KV_STREAM_RUNS;
        }
        if (stream->selects() && n_tokens <= llama_kv_stream::select_max_tokens) {
            res.flags |= GGML_FA_KV_STREAM_SELECT;
        }
        if (stream->split_pages() > 0) {
            res.split      = stream->split(ikv);
            res.split_rows = (int64_t) stream->split_pages()*llama_kv_stream::page_size;
            res.flags     |= GGML_FA_KV_STREAM_SPLIT;
        }
        if (stream->synced()) {
            // the ring (the slot) has the row layout of the pool views
            GGML_ASSERT(sk->nb[1] == layers[ikv].k->nb[1] && sv->nb[1] == layers[ikv].v->nb[1]);
            res.ring        = stream->slot_raw(ikv);
            res.ring_v_offs = stream->slot_v_offs();
            if (stream->n_waves() > 0) {
                res.flags |= GGML_FA_KV_STREAM_WAVES;
            }
        }
        return res;
    }

    // a contiguous copy of the attended pages in the layer's device slot: the graph copies the resident pages, after
    // this ubatch's K/V were stored
    const auto & layer = layers[ikv];
    for (const auto & r : stream->runs(n_kv)) {
        const int64_t rows = (int64_t) r.n*llama_kv_stream::page_size;
        const int64_t src0 = (int64_t) r.slot*llama_kv_stream::page_size;
        const int64_t dst0 = (int64_t) r.page*llama_kv_stream::page_size;
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_2d(ctx, layer.k, layer.k->ne[0], rows, layer.k->nb[1], src0*layer.k->nb[1]),
            ggml_view_2d(ctx, sk,      layer.k->ne[0], rows, sk->nb[1],      dst0*sk->nb[1])));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_2d(ctx, layer.v, layer.v->ne[0], rows, layer.v->nb[1], src0*layer.v->nb[1]),
            ggml_view_2d(ctx, sv,      layer.v->ne[0], rows, sv->nb[1],      dst0*sv->nb[1])));
    }

    res.k = ggml_view_4d(ctx, sk,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(sk->type, hparams.n_embd_head_k(il)), sk->nb[1], ggml_nbytes(sk), 0);
    res.v = ggml_view_4d(ctx, sv,
            hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, 1,
            ggml_row_size(sv->type, hparams.n_embd_head_v(il)), sv->nb[1], ggml_nbytes(sv), 0);

    return res;
}

const llama_kv_stream * llama_kv_cache_context::get_kv_stream() const {
    return kv->get_kv_stream();
}

llama_kv_stream_attn llama_kv_cache_context::get_kv_stream_attn(ggml_context * ctx, ggml_cgraph * gf, int32_t il, uint32_t n_tokens) const {
    return kv->get_kv_stream_attn(ctx, gf, il, n_kv, n_tokens, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_kv_pages(ggml_context * ctx) const {
    return kv->build_input_kv_pages(ctx, n_kv);
}

void llama_kv_cache_context::set_input_kv_pages(ggml_tensor * dst) const {
    kv->set_input_kv_pages(dst, n_kv);
}
