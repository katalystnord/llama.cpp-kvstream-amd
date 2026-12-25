#include "llama-kv-stream.h"

#include "llama-impl.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// flags in memory shared with the device
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "the shared flags are plain 32-bit words");

static inline uint32_t flag_load(const uint32_t * p) {
    return reinterpret_cast<const std::atomic<uint32_t> *>(p)->load(std::memory_order_acquire);
}

static inline void flag_store(uint32_t * p, uint32_t v) {
    reinterpret_cast<std::atomic<uint32_t> *>(p)->store(v, std::memory_order_release);
}

llama_kv_stream::llama_kv_stream(const std::vector<layer> & layers, uint32_t n_slots, uint32_t n_slots_decode, uint32_t kv_size,
        ggml_backend_dev_t dev, bool no_alloc) :
    layers(layers), n_slots(n_slots), kv_size(kv_size), n_pages((kv_size + page_size - 1)/page_size), dev(dev) {
    GGML_ASSERT(!layers.empty());

    for (const auto & l : layers) {
        // the device slots share one row layout
        if (l.k->ne[0] != layers[0].k->ne[0] || l.v->ne[0] != layers[0].v->ne[0]) {
            throw std::runtime_error("KV streaming requires the same K/V width in every layer");
        }
    }

    size_t size = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        host_offs.push_back(size);
        size += (size_t) n_pages*page_size*(row_size(ikv, false) + row_size(ikv, true));
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    if (!buft) {
        buft = ggml_backend_cpu_buffer_type();
    }
    host_size = size;
    host_buf.reset(ggml_backend_buft_alloc_buffer(buft, no_alloc ? 0 : size));
    if (!host_buf) {
        throw std::runtime_error("failed to allocate the KV stream host store");
    }

    if (const char * wave = getenv("LLAMA_KV_STREAM_WAVE")) {
        int pages = 0, n = wave_slots;
        sscanf(wave, "%d,%d", &pages, &n);
        wave_pages = std::max(0, pages);
        // a power of two, so that the slots stay in order when the wave numbers wrap
        wave_slots = 2;
        while ((int) wave_slots*2 <= std::min(n, n_events/2)) {
            wave_slots *= 2;
        }
    }

    // two device slots, each the size of a layer until set_backend knows whether prefill reads the pages in place
    alloc_slots((int64_t) n_pages*page_size, no_alloc);

    // pages stream when a phase's pool cannot hold the context: the prefill pool, or the decode budget, which holds the
    // pool and the slots (at least one ring page)
    const bool streams = n_slots < n_pages || (n_slots_decode > 0 && n_slots_decode <= n_pages);
    if (streams) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto get_iface = (ggml_backend_copy_engine_get_iface_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_copy_engine");
        ce_iface = get_iface ? get_iface() : nullptr;
        if (!ce_iface) {
            throw std::runtime_error(format("KV streaming: the resident budgets cannot hold all %u pages, and %s has no "
                                            "copy engine to stream the rest", n_pages, ggml_backend_dev_name(dev)));
        }
        if (!no_alloc) {
            ce    = ce_iface->init(dev, n_events);
            flags = (uint32_t *) ce_iface->alloc_shared(ce, 2*(layers.size() + wave_slots)*sizeof(uint32_t));
            wave_flags = flags + 2*layers.size();
        }
    }

    page_slot.assign(n_pages, -1);
    slot_page.assign(n_slots, -1);
    page_ring.assign(n_pages, -1);
    page_idle.assign(n_pages, 0);
    dirty.assign(n_pages, 0);
    saved.assign(n_pages, 0);

    const char * debug = getenv("LLAMA_KV_STREAM_DEBUG");
    debug_rotate = debug && strcmp(debug, "rotate") == 0;

    if (const char * timeout = getenv("LLAMA_KV_STREAM_TIMEOUT")) {
        timeout_us = (int64_t) (atof(timeout)*1e6);
    }
    if (const char * frac = getenv("LLAMA_KV_SPLIT")) {
        if (strcmp(frac, "auto") == 0) {
            tuner.on   = true;
            split_frac = split_step; // only to enable the split below; the tuner starts at 0
        } else {
            split_frac = std::clamp((float) atof(frac), 0.0f, 1.0f);
        }
    }
    split_threads = std::max(1, (int) std::thread::hardware_concurrency()*2/3);
    if (const char * threads = getenv("LLAMA_KV_SPLIT_THREADS")) {
        split_threads = std::max(1, atoi(threads));
    }
    if (const char * n = getenv("LLAMA_KV_STREAM_SELECT")) {
        sel_pages = std::max(0, atoi(n));
    }
    if (const char * n = getenv("LLAMA_KV_STREAM_SELECT_EVERY")) {
        sel_every = std::max(1, atoi(n));
    }
    split_desc.resize(layers.size());
    fa_desc.resize(layers.size());
    wave_runs.resize(layers.size()); // graphs keep their addresses
    if (debug_rotate && n_slots < n_pages) {
        LLAMA_LOG_WARN("%s: LLAMA_KV_STREAM_DEBUG=rotate needs a pool that holds the context, ignored\n", __func__);
        debug_rotate = false;
    }

    LLAMA_LOG_INFO("%s: %u of %u pages resident (%u tokens), %10s host store = %8.2f MiB, slots = %8.2f MiB%s\n", __func__,
            n_slots, n_pages, n_slots*page_size, ggml_backend_buffer_name(host_buf.get()), size/1024.0/1024.0,
            ggml_backend_buffer_get_size(slots_buf.get())/1024.0/1024.0, debug_rotate ? " (debug: rotate)" : "");
    if (n_slots_decode > 0) {
        // the decode budget also holds the slots of the pages that stream, so its pool shrinks as more of them stream
        LLAMA_LOG_INFO("%s: between prefills, the decode budget holds up to %u of %u pages (%u tokens)\n", __func__,
                std::min(n_slots_decode, n_pages), n_pages, std::min(n_slots_decode, n_pages)*page_size);
    }
    if (streams) {
        LLAMA_LOG_INFO("%s: the other pages stream from the host store into the ubatches that attend them\n", __func__);
    }
}

llama_kv_stream::~llama_kv_stream() {
    if (sel_n_part > 0) {
        LLAMA_LOG_INFO("%s: page selection: %llu full reads, %llu ubatches with %u streamed pages per layer\n", __func__,
                (unsigned long long) sel_n_full, (unsigned long long) sel_n_part, sel_pages);
        if (sel_n_held > 0) {
            LLAMA_LOG_INFO("%s: page selection: the pages in use held %.2f%% of the attention of the full read after them "
                    "(worst layer %.2f%%)\n", __func__, 100.0*sel_held/sel_n_held, 100.0*sel_held_min);
        }
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop = true;
    }
    cv.notify_all();
    split_cv.notify_all();
    if (copier.joinable()) {
        copier.join();
    }
    if (publisher.joinable()) {
        publisher.join();
    }
    if (splitter.joinable()) {
        splitter.join();
    }
    if (split_pool) {
        ggml_threadpool_free(split_pool);
    }
    for (auto & j : jobs) {
        if (j.wb) {
            ggml_backend_event_free(j.wb);
        }
    }
    if (wb_pending) {
        ggml_backend_event_free(wb_pending);
    }
    if (ce) {
        ce_iface->free(ce);
    }
}

uint32_t llama_kv_stream::slots_for(size_t bytes, size_t bytes_per_cell) {
    return (uint32_t) std::min<size_t>(bytes/(bytes_per_cell*page_size), UINT32_MAX);
}

void llama_kv_stream::alloc_slots(int64_t rows, bool no_alloc) {
    slots_buf.reset();
    ggml_init_params params = {
        /*.mem_size   =*/ 6*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    slots_ctx.reset(ggml_init(params));

    // A slot is one byte tensor (the ring source of ggml_flash_attn_ext_set_kv_stream: a graph copy to another backend
    // carries it along) holding the K rows from byte 0 and the V rows from ring_v_offs; k and v are typed tensors placed
    // inside it.
    ggml_backend_buffer_type_t buft_dev = ggml_backend_buffer_get_type(layers[0].k->buffer);
    const size_t align = ggml_backend_buft_get_alignment(buft_dev);
    const size_t size_k = ggml_row_size(layers[0].k->type, layers[0].k->ne[0])*rows;
    const size_t size_v = ggml_row_size(layers[0].v->type, layers[0].v->ne[0])*rows;
    ring_v_offs = (int64_t) GGML_PAD(size_k, align);
    const int n = has_waves() ? 1 : 2; // one ring, or a slot for every other layer
    for (int s = 0; s < n; ++s) {
        slots[s].raw = ggml_new_tensor_1d(slots_ctx.get(), GGML_TYPE_I8, ring_v_offs + (int64_t) size_v);
        slots[s].k   = ggml_new_tensor_2d(slots_ctx.get(), layers[0].k->type, layers[0].k->ne[0], rows);
        slots[s].v   = ggml_new_tensor_2d(slots_ctx.get(), layers[0].v->type, layers[0].v->ne[0], rows);
        ggml_format_name(slots[s].raw, "kv_stream_slot%d", s);
        ggml_format_name(slots[s].k,   "kv_stream_slot_k%d", s);
        ggml_format_name(slots[s].v,   "kv_stream_slot_v%d", s);
    }
    if (n == 1) {
        slots[1] = slots[0];
    }

    if (no_alloc) {
        // dummy buffer, so that the scheduler does not try to allocate the slots
        slots_buf.reset(ggml_backend_buft_alloc_buffer(buft_dev, 0));
        for (ggml_tensor * t = ggml_get_first_tensor(slots_ctx.get()); t; t = ggml_get_next_tensor(slots_ctx.get(), t)) {
            t->buffer = slots_buf.get();
        }
    } else {
        const size_t size_raw = GGML_PAD(ggml_nbytes(slots[0].raw), align);
        slots_buf.reset(ggml_backend_buft_alloc_buffer(buft_dev, n*size_raw));
        if (slots_buf) {
            char * base = (char *) ggml_backend_buffer_get_base(slots_buf.get());
            for (int s = 0; s < n; ++s) {
                char * p = base + s*size_raw;
                if (ggml_backend_tensor_alloc(slots_buf.get(), slots[s].raw, p) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(slots_buf.get(), slots[s].k,   p) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(slots_buf.get(), slots[s].v,   p + ring_v_offs) != GGML_STATUS_SUCCESS) {
                    slots_buf.reset();
                    break;
                }
            }
        }
    }
    if (!slots_buf) {
        throw std::runtime_error("failed to allocate the KV stream device slots");
    }
    ggml_backend_buffer_clear(slots_buf.get(), 0);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_stream::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    if (host_buf) {
        ret[ggml_backend_buffer_get_type(host_buf.get())] += host_size;
    }
    if (slots_buf && slots[0].raw) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(slots_buf.get());
        const size_t size = ggml_backend_buffer_get_size(slots_buf.get());
        ret[buft] += size > 0 ? size : n_alloc_slots()*GGML_PAD(ggml_nbytes(slots[0].raw), ggml_backend_buft_get_alignment(buft));
    }
    return ret;
}

void llama_kv_stream::set_backend(ggml_backend_t backend, int64_t n_head) {
    this->backend = backend;

    // does the backend's attention take paged K/V for a prefill ubatch too? then prefill needs no gathers
    ggml_init_params params = {
        /*.mem_size   =*/ 32*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };

    const ggml_tensor * pk = layers[0].k;
    const ggml_tensor * pv = layers[0].v;
    const int64_t d    = 256;
    const int64_t n_kv = pk->ne[0]/d;
    const int64_t nb   = 512;

    auto heads = [&](const ggml_tensor * pool) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), pool->type, pool->ne[0], pool->ne[1]);
        return ggml_view_4d(ctx.get(), t, d, t->ne[1], n_kv, 1, t->nb[1], ggml_row_size(t->type, d), ggml_nbytes(t), 0);
    };
    ggml_tensor * q     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, nb, n_head, 1);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, page_size, nb, 1, 1);
    // the kv-stream input: the step tags, then one page table of one page
    ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 3, 2);
    ggml_tensor * fa    = ggml_flash_attn_ext(ctx.get(), q, heads(pk), heads(pv), mask, 1.0f, 0.0f, 0.0f);
    ggml_fa_page_run  probe_run  = { 0, 0, 1, 1 };
    ggml_fa_page_runs probe_runs = { 1, &probe_run };
    ggml_fa_kv_stream probe_kvs  = {};
    probe_kvs.runs = &probe_runs;
    ggml_flash_attn_ext_set_kv_stream(fa, input, nullptr, 0, 1, 1, page_size, &probe_kvs,
            GGML_FA_KV_STREAM_PAGES | GGML_FA_KV_STREAM_RUNS);
    ggml_prec_set_acc(fa, GGML_PREC_F32);

    prefill_paged = ggml_backend_supports_op(backend, fa);
    LLAMA_LOG_INFO("%s: prefill attends %s\n", __func__, prefill_paged ? "the pages directly" : "gathers of the pages");

    // decode always attends the pages directly. A backend that declines it would leave the op to the CPU, whose copy
    // of the device ring is taken when the split starts, before the copy engine has filled it: wrong attention, so
    // refuse here instead
    {
        ggml_tensor * qd = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, 1, n_head, 1);
        ggml_tensor * md = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, page_size, 1, 1, 1);
        ggml_tensor * fd = ggml_flash_attn_ext(ctx.get(), qd, heads(pk), heads(pv), md, 1.0f, 0.0f, 0.0f);
        uint32_t probe_u = 0;
        ggml_fa_kv_stream probe_kvsd = {};
        probe_kvsd.ready    = &probe_u;
        probe_kvsd.consumed = &probe_u;
        ggml_flash_attn_ext_set_kv_stream(fd, input, nullptr, 0, 1, 1, page_size, &probe_kvsd,
                GGML_FA_KV_STREAM_PAGES | GGML_FA_KV_STREAM_SYNC);
        ggml_prec_set_acc(fd, GGML_PREC_F32);
        if (!ggml_backend_supports_op(backend, fd)) {
            throw std::runtime_error(std::string("KV streaming: ") + ggml_backend_name(backend) +
                    " does not attend paged K/V for decode with this model's attention shape");
        }
    }

    // split attention: does the backend's decode attention merge a part from the CPU?
    if (split_frac > 0.0f && !split_q) {
        bool ok = ce && prefill_paged && !debug_rotate;
        if (ok) {
            ggml_tensor * q1   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, 1, n_head, 1);
            ggml_tensor * m1   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, page_size, 1, 1, 1);
            ggml_tensor * fa1  = ggml_flash_attn_ext(ctx.get(), q1, heads(pk), heads(pv), m1, 1.0f, 0.0f, 0.0f);
            float    probe_f = 0.0f;
            uint32_t probe_u = 0;
            ggml_fa_split probe_split = { &probe_f, &probe_u, &probe_f, &probe_f, &probe_u, 1.0f };
            ggml_fa_kv_stream probe_kvs1 = {};
            probe_kvs1.split = &probe_split;
            ggml_flash_attn_ext_set_kv_stream(fa1, input, nullptr, 0, 1, 1, page_size, &probe_kvs1,
                    GGML_FA_KV_STREAM_PAGES | GGML_FA_KV_STREAM_SPLIT);
            ggml_prec_set_acc(fa1, GGML_PREC_F32);
            ok = ggml_backend_supports_op(backend, fa1);
        }
        if (ok) {
            const size_t n_layer = layers.size();
            const size_t rows    = (size_t) decode_max_tokens*n_head; // (query token, head) rows per layer
            split_n_head = n_head;
            split_q     = (float *)    ce_iface->alloc_shared(ce, n_layer*rows*d*sizeof(float));
            split_out   = (float *)    ce_iface->alloc_shared(ce, n_layer*rows*d*sizeof(float));
            split_lse   = (float *)    ce_iface->alloc_shared(ce, n_layer*rows*sizeof(float));
            split_flags = (uint32_t *) ce_iface->alloc_shared(ce, 2*n_layer*sizeof(uint32_t));
            for (size_t ikv = 0; ikv < n_layer; ++ikv) {
                split_desc[ikv] = { split_q + ikv*rows*d, split_flags + ikv, split_out + ikv*rows*d, split_lse + ikv*rows,
                    split_flags + n_layer + ikv, split_desc[ikv].scale };
            }
            if (tuner.on) {
                split_frac = 0.0f;
                LLAMA_LOG_INFO("%s: split attention: the CPU (%d threads) attends a measured share of the pages that "
                        "would stream (auto), shared buffers %.2f MiB\n", __func__, split_threads,
                        n_layer*rows*(2*d + 1)*sizeof(float)/1024.0/1024.0);
            } else {
                LLAMA_LOG_INFO("%s: split attention: the CPU (%d threads) attends %.0f%% of the pages that would stream, "
                        "shared buffers %.2f MiB\n", __func__, split_threads, 100.0*split_frac,
                        n_layer*rows*(2*d + 1)*sizeof(float)/1024.0/1024.0);
            }
        } else {
            LLAMA_LOG_WARN("%s: LLAMA_KV_SPLIT is set, but %s; split attention is off\n", __func__,
                    !ce ? "no pages stream" : !prefill_paged ? "the backend does not attend pages directly" :
                    debug_rotate ? "LLAMA_KV_STREAM_DEBUG=rotate is set" : "the backend's attention does not merge a CPU part");
            split_frac = 0.0f;
            tuner.on   = false;
        }
    }

    // page selection: does the backend's decode attention skip pages and measure the others?
    if (sel_pages > 0 && !sel_shared) {
        const char * why = !ce ? "no pages stream" : debug_rotate ? "LLAMA_KV_STREAM_DEBUG=rotate is set" :
            split_frac > 0.0f || tuner.on ? "it does not combine with split attention" : nullptr;
        if (!why) {
            ggml_tensor * qs = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, 1, n_head, 1);
            ggml_tensor * ms = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, page_size, 1, 1, 1);
            ggml_tensor * fs = ggml_flash_attn_ext(ctx.get(), qs, heads(pk), heads(pv), ms, 1.0f, 0.0f, 0.0f);
            float    probe_f = 0.0f;
            uint32_t probe_u = 0;
            ggml_fa_kv_stream probe_kvss = {};
            probe_kvss.weights       = &probe_f;
            probe_kvss.weights_ready = &probe_u;
            ggml_flash_attn_ext_set_kv_stream(fs, input, nullptr, 0, 1, 1, page_size, &probe_kvss,
                    GGML_FA_KV_STREAM_PAGES | GGML_FA_KV_STREAM_SELECT);
            ggml_prec_set_acc(fs, GGML_PREC_F32);
            why = ggml_backend_supports_op(backend, fs) ? nullptr : "the backend's attention does not measure pages";
        }
        if (why) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_STREAM_SELECT is set, but %s; page selection is off\n", __func__, why);
            sel_pages = 0;
        } else {
            sel_shared = (float *)    ce_iface->alloc_shared(ce, layers.size()*n_pages*sizeof(float));
            sel_ready  = (uint32_t *) ce_iface->alloc_shared(ce, layers.size()*sizeof(uint32_t));
            sel_weights.assign(layers.size()*n_pages, 0.0f);
            sel_active = true; // graphs reserved before the first ubatch count the measurement's scratch
            LLAMA_LOG_INFO("%s: page selection (approximate): between full reads, one ubatch in %u, decode streams at most "
                    "%u pages per layer\n", __func__, sel_every, sel_pages);
        }
    }

    // Without gathers, a slot only holds the pages that stream, packed: the attended pages that are not resident. The
    // pool is full of attended pages whenever any page streams (free slots take attended pages first, and pages outside
    // the attended range leave fewer to attend), so at most n_pages - n_slots stream per ubatch.
    // With no_alloc (memory fitting) the slots are only resized, so memory_breakdown counts what a real context takes.
    if (prefill_paged && !debug_rotate) {
        const bool     no_alloc = ggml_backend_buffer_get_size(slots_buf.get()) == 0;
        const uint32_t n_ring   = has_waves() ? wave_pages*wave_slots :
            std::max<uint32_t>(1, n_pages > n_slots ? n_pages - n_slots : 1);
        alloc_slots((int64_t) n_ring*page_size, no_alloc);
        if (!no_alloc && has_waves()) {
            LLAMA_LOG_INFO("%s: one ring of %u slots of %u streamed pages, %8.2f MiB\n", __func__, wave_slots, wave_pages,
                    ggml_backend_buffer_get_size(slots_buf.get())/1024.0/1024.0);
        } else if (!no_alloc) {
            LLAMA_LOG_INFO("%s: slots hold %u streamed pages, %8.2f MiB\n", __func__, n_ring,
                    ggml_backend_buffer_get_size(slots_buf.get())/1024.0/1024.0);
        }
    }
}

size_t llama_kv_stream::row_size(int32_t ikv, bool is_v) const {
    const ggml_tensor * t = is_v ? layers[ikv].v : layers[ikv].k;
    return ggml_row_size(t->type, t->ne[0]);
}

char * llama_kv_stream::host(int32_t ikv, bool is_v, uint32_t page) const {
    char * base = (char *) ggml_backend_buffer_get_base(host_buf.get()) + host_offs[ikv];
    if (is_v) {
        base += (size_t) n_pages*page_size*row_size(ikv, false);
    }
    return base + (size_t) page*page_size*row_size(ikv, is_v);
}

void llama_kv_stream::zero_host(uint32_t page) {
    // rows nobody wrote are masked, but must not hold NaNs (0*NaN in P*V)
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        memset(host(ikv, false, page), 0, page_size*row_size(ikv, false));
        memset(host(ikv, true,  page), 0, page_size*row_size(ikv, true));
    }
    saved[page] = 1;
}

void llama_kv_stream::assign(uint32_t page, uint32_t slot) {
    GGML_ASSERT(page_slot[page] < 0 && slot_page[slot] < 0);

    page_slot[page] = slot;
    slot_page[slot] = page;
    dirty[page] = 0;
    layout_id++;

    if (saved[page]) {
        GGML_ASSERT(backend && "llama_kv_stream: no backend for page moves");
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            for (bool is_v : { false, true }) {
                const size_t bytes = page_size*row_size(ikv, is_v);
                ggml_backend_tensor_set_async(backend, is_v ? layers[ikv].v : layers[ikv].k, host(ikv, is_v, page), slot*bytes, bytes);
            }
        }
    }
}

void llama_kv_stream::evict(uint32_t page) {
    const int32_t slot = page_slot[page];
    GGML_ASSERT(slot >= 0);

    if (dirty[page]) {
        GGML_ASSERT(backend && "llama_kv_stream: no backend for page moves");
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            for (bool is_v : { false, true }) {
                const size_t bytes = page_size*row_size(ikv, is_v);
                const ggml_tensor * t = is_v ? layers[ikv].v : layers[ikv].k;
                // with the copy engine, a DMA write-back can deadlock with its copies (see copy_to_host in copy-engine.cu)
                if (!ce || !ce_iface->copy_to_host(backend, host(ikv, is_v, page), (const char *) t->data + slot*bytes, bytes)) {
                    ggml_backend_tensor_get_async(backend, t, host(ikv, is_v, page), slot*bytes, bytes);
                }
            }
        }
        saved[page] = 1;
        dirty[page] = 0;

        // the copies that stream this page must wait for the write-back
        if (ce) {
            if (!wb_pending) {
                wb_pending = ggml_backend_event_new(dev);
            }
            ggml_backend_event_record(wb_pending, backend);
        }
    }

    page_slot[page] = -1;
    slot_page[slot] = -1;
    layout_id++;
}

void llama_kv_stream::prepare(const std::vector<uint32_t> & cells, uint32_t n_kv,
        const std::function<bool(uint32_t page)> & visible, const std::function<bool(uint32_t page)> & used) {
    GGML_ASSERT(n_kv % page_size == 0);

    n_prepared++;
    sel_harvest();

    const uint32_t n_att = std::min(n_kv/page_size, n_pages);

    std::vector<uint8_t> written(n_pages, 0);
    for (uint32_t c : cells) {
        written[c/page_size] = 1;
    }

    // a gather attends every column of its contiguous copy: there masked pages have to hold real rows as well
    const bool table_read = cells.size() <= decode_max_tokens || prefill_paged;
    std::vector<uint8_t> needed(n_pages, 0);
    for (uint32_t p = 0; p < n_att; ++p) {
        needed[p] = written[p] || !table_read || used(p);
    }

    if (debug_rotate) {
        // every page moves: write back the resident ones, then bring the needed ones into rotated slots
        rotation++;
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (page_slot[p] >= 0) {
                evict(p);
            }
        }
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (p < n_att || written[p]) {
                assign(p, (p + rotation) % n_slots);
            }
        }
    } else {
        uint32_t free_slot = 0;
        auto next_free = [&]() {
            while (free_slot < n_slots && slot_page[free_slot] >= 0) {
                free_slot++;
            }
            return free_slot;
        };

        // the page to give up for another one: the oldest that the ubatch does not need, else the oldest (n_pages: none)
        auto find_victim = [&](bool idle_only) {
            uint32_t oldest = n_pages;
            for (uint32_t p = 0; p < n_pages; ++p) {
                if (page_slot[p] < 0 || written[p]) {
                    continue;
                }
                if (!needed[p]) {
                    return p;
                }
                oldest = std::min(oldest, p);
            }
            return idle_only ? n_pages : oldest;
        };

        // the written pages are resident: evict another page if there is no free slot
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (!written[p] || page_slot[p] >= 0) {
                continue;
            }
            uint32_t slot = next_free();
            if (slot == n_slots) {
                const uint32_t victim = find_victim(false);
                GGML_ASSERT(victim < n_pages && "llama_kv_stream: the pool is smaller than a ubatch");
                slot = page_slot[victim];
                evict(victim);
            }
            assign(p, slot);
        }

        // free slots take the newest attended pages, and then the slots of idle pages do, a few per ubatch: loading a
        // page costs as much as streaming it once
        uint32_t n_swaps = 0;
        for (uint32_t p = n_att; p-- > 0; ) {
            if (page_slot[p] >= 0 || !needed[p]) {
                continue;
            }
            uint32_t slot = next_free();
            if (slot == n_slots) {
                const uint32_t victim = n_swaps < max_swaps ? find_victim(true) : n_pages;
                if (victim == n_pages) {
                    break;
                }
                slot = page_slot[victim];
                evict(victim);
                n_swaps++;
            }
            assign(p, slot);
        }
    }

    for (uint32_t c : cells) {
        dirty[c/page_size] = 1;
    }

    // the attended pages that are not resident stream: packed for the decode kernel, in place for a gather
    const bool decode = table_read;

    // a gather's graph writes the resident pages into the slots without waiting for the copy engine: a prefetch still
    // on its way there would land on top of them
    if (!decode) {
        drain();
    }

    std::fill(page_ring.begin(), page_ring.end(), -1);
    n_streamed = 0;

    // masked pages that are not resident: the table points at rows that exist, and the mask hides them
    idle_slot = page_slot[cells[0]/page_size];
    for (uint32_t p = 0; p < n_pages; ++p) {
        page_idle[p] = p < n_att && !needed[p] && page_slot[p] < 0;
    }

    // split attention: the CPU takes its share of the pages that would stream, the oldest ones, while they form one
    // block from the first page (the oldest pages are the first to leave the pool, so they usually do). It attends them
    // without a mask, so only pages whose every cell each query token may see
    n_split = 0;
    if (split_q) {
        const bool decode_ub = cells.size() <= decode_max_tokens;
        uint32_t n_out = 0;
        for (uint32_t p = 0; p < n_att; ++p) {
            n_out += page_slot[p] < 0 && !page_idle[p];
        }
        const float share = tuner.on ? split_tune(n_out, decode_ub, *std::min_element(cells.begin(), cells.end())) : split_frac;
        if (decode_ub) {
            const uint32_t n_want = std::min(n_att, (uint32_t) (share*n_out));
            while (n_split < n_want && page_slot[n_split] < 0 && visible(n_split)) {
                n_split++;
            }
        }
    }

    sel_partial = false;
    if (sel_shared) {
        uint32_t n_out = 0;
        for (uint32_t p = 0; p < n_att; ++p) {
            const bool out = page_slot[p] < 0 && !page_idle[p];
            n_out += out;
            if (out && sel_valid && !sel_known[p]) {
                sel_reset(); // nothing was measured for the page: another conversation's, or a new one
            }
        }
        sel_partial = sel_step(cells.size(), *std::min_element(cells.begin(), cells.end()), n_out);
        if (sel_active && !sel_partial) {
            sel_known = needed;
        }
    }

    // a wave's pages are copied together: no run goes on into the next wave
    const auto starts_wave = [&](uint32_t i) { return has_waves() && i % wave_pages == 0; };

    std::vector<run> copies;
    for (uint32_t p = 0; p < n_att; ++p) {
        if (page_slot[p] >= 0 || page_idle[p]) {
            continue;
        }
        if (!saved[p]) {
            zero_host(p);
        }
        if (p < n_split) {
            continue; // the CPU reads it in the host store
        }
        if (sel_partial) {
            continue; // the layers stream their own (sel_choose)
        }
        page_ring[p] = n_streamed++;
        const uint32_t dst = decode ? page_ring[p] : p;
        if (!copies.empty() && copies.back().page + copies.back().n == p && copies.back().slot + copies.back().n == dst &&
            !starts_wave(dst)) {
            copies.back().n++;
        } else {
            copies.push_back({ p, dst, 1 });
        }
    }

    if (sel_partial) {
        sel_choose(n_att);
        n_streamed = sel_pages;
    }

    // packed, the streamed pages must fit the slots (sized in set_backend)
    GGML_ASSERT(!decode || has_waves() || (int64_t) n_streamed*page_size <= slots[0].k->ne[1]);

    run_list.clear();
    for (uint32_t p = 0; p < n_att && !sel_partial; ++p) { // the runs are for prefill
        if (page_idle[p]) {
            continue; // not attended at all
        }
        const int32_t pool = page_slot[p] >= 0;
        const int32_t pos  = pool ? page_slot[p] : page_ring[p];
        if (!run_list.empty() && run_list.back().pool == pool && run_list.back().pos + run_list.back().n == pos &&
            run_list.back().page + run_list.back().n == (int32_t) p && (pool || !starts_wave(pos))) {
            run_list.back().n++;
        } else {
            run_list.push_back({ (int32_t) p, pos, 1, pool, !pool && has_waves() ? pos/(int32_t) wave_pages : 0 });
        }
    }
    runs_desc = { (int32_t) run_list.size(), run_list.data() };

    if (n_waves() > 0) {
        wave_first = wave_next;
        wave_next += (uint32_t) layers.size()*n_waves();
    }
    if (has_waves() && cells.size() > decode_max_tokens) {
        // each layer finds its waves in other slots of the ring
        wave_run_list.assign(layers.size(), run_list);
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            for (auto & r : wave_run_list[ikv]) {
                r.pos = r.pool ? r.pos : (int32_t) ring_page(ikv, r.pos);
            }
            wave_runs[ikv] = { (int32_t) wave_run_list[ikv].size(), wave_run_list[ikv].data() };
        }
    }

    if (n_split > 0) {
        split_tag++;
        {
            std::lock_guard<std::mutex> lock(mtx);
            split_jobs.push_back({ split_tag, n_split*page_size, (uint32_t) cells.size() });
        }
        split_cv.notify_all();
        if (!splitter.joinable()) {
            splitter = std::thread([this]() { splitter_main(); });
        }
    }

    if (n_streamed == 0) {
        return;
    }

    GGML_ASSERT(ce && "llama_kv_stream: no copy engine");

    tag++;
    {
        std::lock_guard<std::mutex> lock(mtx);
        // after a full read, the next ubatch streams the pages it chooses
        const bool ahead = cells.size() <= decode_max_tokens && (!sel_active || sel_partial || sel_every == 1);
        jobs.push_back({ tag, sel_partial ? sel_copies : std::make_shared<const layer_runs>(1, std::move(copies)), wb_pending,
            ahead, n_prepared, n_waves(), wave_first });
        n_jobs++;
    }
    wb_pending = nullptr;
    cv.notify_all();

    if (!copier.joinable()) {
        copier    = std::thread([this]() { copier_main(); });
        publisher = std::thread([this]() { publisher_main(); });
    }
}

void llama_kv_stream::sel_reset() {
    sel_valid   = false;
    sel_pending = 0;
    sel_copies.reset();
}

void llama_kv_stream::sel_harvest() {
    if (sel_pending == 0) {
        return;
    }
    const uint32_t t = sel_pending;
    sel_pending = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        if (flag_load(sel_ready + ikv) != t) {
            return; // still running (or it did not measure): read every page once more
        }
    }
    // no later graph was queued, so nothing writes them now
    std::copy(sel_shared, sel_shared + sel_weights.size(), sel_weights.begin());

    if (sel_copies) {
        // how good were the pages in use until this full read? The resident ones count as attended
        double sum = 0.0;
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            const float * w = sel_weights.data() + ikv*n_pages;
            double all = 0.0, held = 0.0;
            for (uint32_t p = 0; p < sel_n_att; ++p) {
                all  += w[p];
                held += page_slot[p] >= 0 || sel_ring[ikv*n_pages + p] >= 0 ? w[p] : 0.0f;
            }
            const double share = all > 0.0 ? held/all : 1.0;
            sum += share;
            sel_held_min = std::min(sel_held_min, share);
        }
        sel_held += sum/layers.size();
        sel_n_held++;
        sel_copies.reset();
    }
    sel_valid = true;
    sel_left  = sel_every - 1;
}

bool llama_kv_stream::sel_step(uint32_t n_tokens, uint32_t cell0, uint32_t n_out) {
    // speculative decoding takes back a few cells all the time; further back, the text is another one
    const bool back = cell0 + page_size < sel_cell0;
    sel_cell0 = cell0;
    if (n_tokens > decode_max_tokens || back) {
        sel_reset();
    }
    // a long draft reads every page without measuring, and leaves the choice as it is
    sel_active = n_tokens <= select_max_tokens && n_out > 0;
    if (!sel_active) {
        return false;
    }
    sel_tag++;
    if (sel_valid && sel_left > 0 && n_out > sel_pages) {
        sel_left--;
        sel_n_part++;
        return true;
    }
    sel_valid   = false;
    sel_pending = sel_tag;
    sel_n_full++;
    return false;
}

void llama_kv_stream::sel_choose(uint32_t n_att) {
    if (sel_copies && sel_layout == layout_id && sel_n_att == n_att && sel_idle == page_idle) {
        return;
    }
    sel_layout = layout_id;
    sel_n_att  = n_att;
    sel_idle   = page_idle;

    std::vector<uint32_t> out;
    for (uint32_t p = 0; p < n_att; ++p) {
        if (page_slot[p] < 0 && !page_idle[p]) {
            out.push_back(p);
        }
    }
    GGML_ASSERT(out.size() > sel_pages);

    sel_ring.assign(layers.size()*n_pages, -1);
    auto res = std::make_shared<layer_runs>(layers.size());
    std::vector<uint32_t> best;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const float * w = sel_weights.data() + ikv*n_pages;
        best = out;
        // the newer page of two equal ones
        std::nth_element(best.begin(), best.begin() + sel_pages, best.end(), [&](uint32_t a, uint32_t b) {
            return w[a] != w[b] ? w[a] > w[b] : a > b;
        });
        best.resize(sel_pages);
        std::sort(best.begin(), best.end());
        auto & runs = (*res)[ikv];
        for (uint32_t i = 0; i < sel_pages; ++i) {
            sel_ring[ikv*n_pages + best[i]] = i;
            if (!runs.empty() && runs.back().page + runs.back().n == best[i] && !(has_waves() && i % wave_pages == 0)) {
                runs.back().n++;
            } else {
                runs.push_back({ best[i], i, 1 });
            }
        }
    }
    sel_copies = std::move(res);
}

template <typename F>
bool llama_kv_stream::wait_for(F cond, const char * what, int32_t ikv, uint32_t wait_tag) {
    const int64_t t0 = ggml_time_us();
    for (uint32_t i = 0; !cond(); ++i) {
        if (stop) {
            return false;
        }
        cpu_relax();
        if (i % 1024 == 0 && ggml_time_us() - t0 > timeout_us) {
            LLAMA_LOG_ERROR("%s: stalled for %.1f s waiting for %s (layer %d, tag %u)\n", __func__,
                    (ggml_time_us() - t0)/1e6, what, ikv, wait_tag);
            log_state();
            GGML_ABORT("KV streaming stalled");
        }
    }
    return true;
}

void llama_kv_stream::log_state() const {
    LLAMA_LOG_ERROR("%s: tag %u, jobs %llu queued / %llu done, layer copies %llu queued / %llu published\n", __func__, tag,
            (unsigned long long) n_jobs, (unsigned long long) n_jobs_done.load(),
            (unsigned long long) n_enqueued.load(), (unsigned long long) n_published.load());
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        LLAMA_LOG_ERROR("%s:   layer %2zu: ready %u consumed %u\n", __func__, ikv,
                flag_load(ready(ikv)), flag_load(consumed(ikv)));
    }
    for (uint32_t s = 0; has_waves() && s < wave_slots; ++s) {
        LLAMA_LOG_ERROR("%s:   ring slot %u: ready %u consumed %u (waves %u to %u in this ubatch)\n", __func__, s,
                flag_load(wave_flags + s), flag_load(wave_flags + wave_slots + s), wave_first, wave_next);
    }
}

void llama_kv_stream::copier_main() {
    uint64_t g = 0;

    // the last layer that read each device slot, and its tag
    span reader[2] = { { -1, 0 }, { -1, 0 } };

    prefetch pf;

    // The copies are queued in units: a layer, or with waves a wave of a layer. Unit u of a job that starts with tag t (or
    // wave number t) goes into the next slot once the slot's previous reader released it; false if stopping
    auto queue_unit = [&](uint32_t u, uint32_t t, uint32_t n_waves, const layer_runs & all, bool is_prefetch) {
        const bool     waves = n_waves > 0;
        const int32_t  ikv   = waves ? u/n_waves : u;
        const uint32_t wave  = waves ? u % n_waves : 0;
        const uint32_t ws    = waves ? (t + u) % wave_slots : 0;
        const int      s     = waves ? 0 : ikv % 2;
        if (waves) {
            t += u + 1; // what the flags of the slot get
            if (!wait_for([&]() { return (int32_t) (flag_load(wave_flags + wave_slots + ws) - (t - wave_slots)) >= 0; },
                          "the attention to release a slot of the ring", ikv, t)) {
                return false;
            }
        } else if (reader[s].ikv >= 0) {
            const span r = reader[s];
            if (!wait_for([&]() { return flag_load(consumed(r.ikv)) >= r.tag; },
                          "the attention to release a slot", r.ikv, r.tag)) {
                return false;
            }
        }
        if (!wait_for([&]() { return g - n_published.load(std::memory_order_acquire) < (uint64_t) n_events; },
                      "a free copy event", ikv, t)) {
            return false;
        }

        for (const auto & r : runs_of(all, ikv)) {
            if (waves && r.slot/wave_pages != wave) {
                continue;
            }
            const size_t dst_page = waves ? ws*wave_pages + r.slot % wave_pages : r.slot;
            for (bool is_v : { false, true }) {
                ggml_tensor * dst = is_v ? slots[s].v : slots[s].k;
                const size_t bytes = (size_t) page_size*row_size(ikv, is_v);
                ce_iface->copy_to_device(ce, (char *) dst->data + dst_page*bytes, host(ikv, is_v, r.page), r.n*bytes);
            }
        }
        ce_iface->record(ce, g % n_events);
        spans[g % n_events] = { ikv, t, is_prefetch, waves ? wave_flags + ws : flags + ikv };
        {
            // under the lock, so that a publisher about to sleep cannot miss it
            std::lock_guard<std::mutex> lock(mtx);
            n_enqueued.store(++g, std::memory_order_release);
        }
        cv.notify_all();
        // a prefetched slot has no reader until the next job claims it
        if (!is_prefetch && !waves) {
            reader[s] = { ikv, t };
        }
        return true;
    };

    const uint32_t n_layer = layers.size();

    // units of a job with that many waves per layer, and how many of them are prefetched
    auto n_units = [&](uint32_t n_waves) { return n_layer*std::max(1u, n_waves); };
    auto n_ahead = [&](uint32_t n_waves) { return std::min(n_units(n_waves), n_waves > 0 ? wave_slots : (uint32_t) n_prefetch); };

    // of the prefetched layers
    auto same_copies = [&](const layer_runs & la, const layer_runs & lb, uint32_t n_waves) {
        const uint32_t n_per_layer = std::max(1u, n_waves);
        for (uint32_t ikv = 0; ikv < (n_ahead(n_waves) + n_per_layer - 1)/n_per_layer; ++ikv) {
            const auto & a = runs_of(la, ikv);
            const auto & b = runs_of(lb, ikv);
            if (a.size() != b.size() || !std::equal(a.begin(), a.end(), b.begin(), [](const run & x, const run & y) {
                return x.page == y.page && x.slot == y.slot && x.n == y.n;
            })) {
                return false;
            }
        }
        return true;
    };

    while (true) {
        job j;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&]() { return stop || !jobs.empty(); });
            if (stop) {
                return;
            }
            j = std::move(jobs.front());
            jobs.pop_front();
        }

        if (j.wb) {
            ggml_backend_event_synchronize(j.wb);
            ggml_backend_event_free(j.wb);
        }

        // the prefetched layers hold this job's pages if it is the ubatch right after the prefetch's job and streams the
        // same copies: publish them once they landed. A ubatch in between that streamed nothing does not advance the tag,
        // and may have evicted pages that the prefetch copied before their write-back.
        uint32_t first = 0;
        const uint32_t t0 = j.n_waves > 0 ? j.first : j.tag;
        if (pf.valid && pf.ubatch == j.ubatch && pf.epoch == epoch.load(std::memory_order_acquire) &&
            pf.n_waves == j.n_waves && same_copies(*pf.copies, *j.copies, j.n_waves)) {
            if (!wait_for([&]() { return n_published.load(std::memory_order_acquire) >= pf.g_end; },
                          "the prefetched copies to land", 0, j.tag)) {
                return;
            }
            first = n_ahead(j.n_waves);
            for (uint32_t u = 0; u < first; ++u) {
                if (j.n_waves > 0) {
                    flag_store(wave_flags + (t0 + u) % wave_slots, t0 + u + 1);
                } else {
                    flag_store(flags + u, j.tag);
                    reader[u % 2] = { (int32_t) u, j.tag };
                }
            }
        }
        pf.valid = false;

        for (uint32_t u = first; u < n_units(j.n_waves); ++u) {
            if (!queue_unit(u, t0, j.n_waves, *j.copies, false)) {
                return;
            }
        }

        // nothing queued behind a decode ubatch: copy the first layers of the next one while the host works
        bool idle = false;
        if (j.ahead) {
            std::lock_guard<std::mutex> lock(mtx);
            idle = jobs.empty() && !stop;
        }
        if (idle) {
            pf.epoch = epoch.load(std::memory_order_acquire);
            const uint32_t t1 = j.n_waves > 0 ? j.first + n_units(j.n_waves) : j.tag + 1;
            for (uint32_t u = 0; u < n_ahead(j.n_waves); ++u) {
                if (!queue_unit(u, t1, j.n_waves, *j.copies, true)) {
                    return;
                }
            }
            pf.valid  = true;
            pf.ubatch = j.ubatch + 1;
            pf.g_end  = g;
            pf.copies = std::move(j.copies);
            pf.n_waves = j.n_waves;
        }

        n_jobs_done.fetch_add(1, std::memory_order_release);
    }
}

void llama_kv_stream::publisher_main() {
    uint64_t g = 0;

    while (true) {
        // spin briefly for the next copy, then sleep until the copier queues one
        for (int i = 0; i < 4096 && n_enqueued.load(std::memory_order_acquire) <= g; ++i) {
            cpu_relax();
        }
        if (n_enqueued.load(std::memory_order_acquire) <= g) {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&]() { return stop || n_enqueued.load(std::memory_order_acquire) > g; });
            if (stop) {
                return;
            }
        }

        const span sp = spans[g % n_events];
        if (!wait_for([&]() { return ce_iface->done(ce, g % n_events); }, "copies to land", sp.ikv, sp.tag)) {
            return;
        }

        if (!sp.prefetch) {
            flag_store(sp.flag, sp.tag);
        }
        n_published.store(++g, std::memory_order_release);
    }
}

// LLAMA_KV_SPLIT=auto: the share for the coming ubatch. The time between two consecutive decode prepares is the previous
// ubatch's (with the host's sampling), and the distance between their first cells is the tokens it kept (the accepted
// drafts plus one when verifying drafts: rejected cells are written again). Both count for the share that ubatch
// used. Windows of split_window ubatches after the first two (graph rebuild); a window's time per token is its total
// time over its total tokens, without ubatches slower than three times the median.
float llama_kv_stream::split_tune(uint32_t n_out, bool decode, uint32_t cell0) {
    auto & t = tuner;
    const int64_t now = ggml_time_us();
    const bool counted = decode && t.n_last + 1 == n_prepared && n_out > 0 &&
        cell0 > t.c_last && cell0 - t.c_last <= decode_max_tokens;
    if (counted) {
        if (t.skip > 0) {
            t.skip--;
        } else {
            t.samples.push_back({ now - t.t_last, cell0 - t.c_last });
        }
    }
    if (decode) {
        t.t_last = now;
        t.n_last = n_prepared;
        t.c_last = cell0;
    }
    if (n_out == 0) {
        return 0.0f; // every attended page is resident: nothing to split
    }

    const float cur = t.phase == 1 ? t.probe : t.base;
    if (t.phase == 2) {
        // settled: look again after a while, or when the streamed part has changed by a quarter
        if (counted && ++t.settled >= 512) {
            t.phase = 0;
        } else if (n_out > t.n_out + t.n_out/4 || n_out + n_out/4 < t.n_out) {
            t.phase = 0;
        }
        if (t.phase == 0) {
            t.samples.clear();
            t.skip = 2;
            t.turned = false;
            t.leaped = false;
        }
        return t.base;
    }
    if ((int) t.samples.size() < split_window) {
        return cur;
    }

    std::vector<int64_t> dts;
    for (const auto & x : t.samples) {
        dts.push_back(x.first);
    }
    std::nth_element(dts.begin(), dts.begin() + dts.size()/2, dts.end());
    const int64_t median = dts[dts.size()/2];
    int64_t  sum_us  = 0;
    uint64_t sum_tok = 0;
    for (const auto & x : t.samples) {
        if (x.first <= 3*median) {
            sum_us  += x.first;
            sum_tok += x.second;
        }
    }
    const double mean = (double) sum_us/std::max<uint64_t>(sum_tok, 1); // us per token
    t.samples.clear();
    t.skip = 2;

    auto settle = [&]() {
        t.phase   = 2;
        t.settled = 0;
        t.n_out   = n_out;
        if (getenv("LLAMA_KV_SPLIT_DEBUG")) {
            fprintf(stderr, "llama_kv_stream: split auto: settled at %.2f (%.1f ms per token, %u streamed pages)\n",
                    t.base, t.t_base/1e3, n_out);
        }
        return t.base;
    };
    auto try_probe = [&]() {
        const float p = std::clamp(t.base + t.dir*split_step, 0.0f, 0.9f);
        if (fabsf(p - t.base) < 1e-3f) {
            return false;
        }
        t.probe = p;
        t.phase = 1;
        return true;
    };

    if (getenv("LLAMA_KV_SPLIT_DEBUG")) {
        fprintf(stderr, "llama_kv_stream: split auto: share %.2f: %.1f ms per token\n", cur, mean/1e3);
    }
    if (t.phase == 0) {
        t.t_base = mean;
        if (try_probe()) {
            return t.probe;
        }
        t.dir = -t.dir;
        return try_probe() ? t.probe : settle();
    }
    // a probe: keep it if it is at least 2% faster, then go on in the same direction
    if (mean < 0.98*t.t_base) {
        t.base   = t.probe;
        t.t_base = mean;
        t.turned = true; // having improved, do not turn back
        return try_probe() ? t.probe : settle();
    }
    // the first step from no split may not cover the split's fixed cost while larger shares pay (found on the second
    // machine: 0.1 under 2%, 0.2 to 0.5 about 4% each): from 0, try one step further once before settling
    if (t.base == 0.0f && t.dir > 0.0f && !t.leaped && t.probe < 2*split_step - 1e-3f) {
        t.leaped = true;
        t.probe  = 2*split_step;
        return t.probe;
    }
    if (!t.turned) {
        t.turned = true;
        t.dir = -t.dir;
        if (try_probe()) {
            return t.probe;
        }
    }
    t.phase = 0;
    return settle();
}

void llama_kv_stream::splitter_main() {
    ggml_threadpool_params tpp = ggml_threadpool_params_default(split_threads);
    split_pool = ggml_threadpool_new(&tpp);

    // LLAMA_KV_SPLIT_DEBUG: per 32 ubatches, the time the worker waited for Q and the time it attended, per ubatch
    const bool debug = getenv("LLAMA_KV_SPLIT_DEBUG") != nullptr;
    int64_t t_wait = 0, t_attend = 0, n_done = 0;

    const int32_t n_layer = (int32_t) layers.size();
    for (;;) {
        split_job job;
        {
            std::unique_lock<std::mutex> lock(mtx);
            split_cv.wait(lock, [&]() { return stop || !split_jobs.empty(); });
            if (stop) {
                return;
            }
            job = split_jobs.front();
            split_jobs.pop_front();
        }
        // the layers in graph order: each starts when the GPU has handed over its Q
        for (int32_t ikv = 0; ikv < n_layer; ++ikv) {
            const int64_t t0 = ggml_time_us();
            if (!wait_for([&]() { return flag_load(split_flags + ikv) >= job.tag; },
                    "Q for split attention", ikv, job.tag)) {
                return;
            }
            const int64_t t1 = ggml_time_us();
            split_layer(ikv, job.n_rows, job.n_tok);
            flag_store(split_flags + n_layer + ikv, job.tag);
            // the wait for layer 0 includes the time between ubatches
            t_wait   += ikv > 0 ? t1 - t0 : 0;
            t_attend += ggml_time_us() - t1;
        }
        if (debug && ++n_done % 32 == 0) {
            fprintf(stderr, "llama_kv_stream: split: %u rows, %u tokens: waited %.1f ms for Q (layers 1+), attended "
                    "%.1f ms (%.1f GB/s), per ubatch\n", job.n_rows, job.n_tok, t_wait/32e3, t_attend/32e3,
                    (double) job.n_rows*n_layer*(row_size(0, false) + row_size(0, true))/(t_attend/32e6)/1e9);
            t_wait = t_attend = 0;
        }
    }
}

// attention of Q over the layer's first n_rows K/V rows, in place in the host store, into the shared buffers
void llama_kv_stream::split_layer(int32_t ikv, uint32_t n_rows, uint32_t n_tok) {
    const int64_t d    = 256;
    const size_t  rows = (size_t) decode_max_tokens*split_n_head;

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };

    auto heads = [&](bool is_v) {
        const ggml_tensor * pool = is_v ? layers[ikv].v : layers[ikv].k;
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), pool->type, pool->ne[0], n_rows);
        t->data = host(ikv, is_v, 0);
        return ggml_view_3d(ctx.get(), t, d, n_rows, pool->ne[0]/d, t->nb[1], ggml_row_size(t->type, d), 0);
    };
    ggml_tensor * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, n_tok, split_n_head);
    q->data = split_q + ikv*rows*d;

    ggml_tensor * fa = ggml_flash_attn_ext(ctx.get(), q, heads(false), heads(true), nullptr, split_desc[ikv].scale, 0.0f, 0.0f);
    fa->data = split_out + ikv*rows*d;
    ggml_flash_attn_ext_set_lse(fa, split_lse + ikv*rows);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(gf, fa);

    ggml_cplan plan = ggml_graph_plan(gf, split_threads, split_pool);
    if (plan.work_size > split_work.size()) {
        split_work.resize(plan.work_size);
    }
    plan.work_data = split_work.data();
    ggml_graph_compute(gf, &plan);
}

void llama_kv_stream::drain() {
    if (!copier.joinable()) {
        return;
    }
    wait_for([&]() {
        return n_jobs_done.load(std::memory_order_acquire) == n_jobs &&
               n_published.load(std::memory_order_acquire) == n_enqueued.load(std::memory_order_acquire);
    }, "the copy queue to drain", -1, tag);
    // after the wait: a job still running could take the new epoch for its prefetch
    epoch.fetch_add(1, std::memory_order_acq_rel);
}

void llama_kv_stream::cancel() {
    sel_reset();
    // no attention is left that could release the slots or hand over Q for the current tags: do it in its place, so that
    // the threads finish the work queued for the graph that did not run
    if (copier.joinable()) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            flag_store(consumed(ikv), tag);
        }
        for (uint32_t s = 0; s < wave_slots; ++s) {
            flag_store(wave_flags + wave_slots + s, wave_next); // every wave handed out so far
        }
    }
    if (splitter.joinable()) {
        const size_t n_layer = layers.size();
        for (size_t ikv = 0; ikv < n_layer; ++ikv) {
            flag_store(split_flags + ikv, split_tag);
        }
        wait_for([&]() { return flag_load(split_flags + 2*n_layer - 1) >= split_tag; }, "split attention to finish",
                (int32_t) n_layer - 1, split_tag);
    }
    drain();
}

void llama_kv_stream::check_budget(uint32_t n_ubatch, size_t size_decode) const {
    // a ubatch's cells are resident; they start anywhere in a page
    const uint32_t n_min = std::min(n_pages, std::max(8u, n_ubatch/page_size + 2));
    if (n_slots < n_min) {
        throw std::runtime_error(format("KV streaming: the resident budget holds %u pages, at least %u are needed for "
                "ubatches of %u tokens", n_slots, n_min, n_ubatch));
    }
    if (size_decode == 0 || !ring_packed()) {
        return;
    }
    // the decode budget also holds the slots, which grow with the context: it has to do for a full one
    size_t page_pool = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        page_pool += page_size*(row_size(ikv, false) + row_size(ikv, true));
    }
    const uint32_t n_dec = std::min(n_pages, 8u);
    const size_t   need  = n_dec*page_pool + (has_waves() ? ring_size() : std::max(n_pages - n_dec, 1u)*ring_page_size());
    if (size_decode < need) {
        throw std::runtime_error(format("KV streaming: the decode budget (%zu MiB) is too small for a context of %u "
                "tokens, at least %zu MiB are needed", size_decode/(1024*1024), kv_size, need/(1024*1024) + 1));
    }
}

int64_t llama_kv_stream::row(uint32_t cell) const {
    const int32_t slot = page_slot[cell/page_size];
    GGML_ASSERT(slot >= 0);
    return (int64_t) slot*page_size + cell % page_size;
}

void llama_kv_stream::set_input(ggml_tensor * dst, uint32_t n_kv) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->ne[1] == 1 + (int64_t) layers.size());

    int32_t * data = (int32_t *) dst->data;
    const int64_t nc = dst->ne[0];
    std::fill(data, data + nc, 0);
    data[0] = (int32_t) tag;
    data[1] = (int32_t) split_tag;
    if (sel_active) {
        GGML_ASSERT(nc >= 3);
        data[2] = (int32_t) sel_tag;
    }

    // the CPU's pages come first and are not in the table
    const int64_t n_table = (int64_t) n_kv/page_size - n_split;
    const int64_t n_wave  = n_waves();
    GGML_ASSERT(n_table + (n_wave > 0 ? 1 + n_wave : 0) <= nc);
    int32_t * table = data + nc;
    for (int64_t i = 0; i < nc; ++i) {
        if (i >= n_table) {
            table[i] = 0;
            continue;
        }
        const int64_t p = i + n_split;
        GGML_ASSERT(page_slot[p] >= 0 || page_ring[p] >= 0 || page_idle[p] || sel_partial);
        table[i] = page_slot[p] >= 0 ? page_slot[p] : page_idle[p] ? idle_slot : -1 - page_ring[p];
    }
    for (int64_t l = 2; l < dst->ne[1]; ++l) {
        std::copy(table, table + nc, data + l*nc);
    }
    for (int64_t l = 0; sel_partial && l < (int64_t) layers.size(); ++l) {
        for (int64_t p = 0; p < n_table; ++p) {
            if (page_slot[p] < 0) {
                const int32_t r = sel_ring[l*n_pages + p];
                table[l*nc + p] = r >= 0 ? -1 - r : GGML_FA_PAGE_SKIP;
            }
        }
    }

    // waves: ring pages of the layer's slots, and after the table the layer's first wave and where each one ends: at the
    // first page of the next one, so that the resident pages in between go along
    for (int64_t l = 0; n_wave > 0 && l < (int64_t) layers.size(); ++l) {
        int32_t * t = table + l*nc;
        int32_t * w = t + n_table;
        w[0] = (int32_t) wave_of(l);
        int64_t cur = 0;
        for (int64_t p = 0; p < n_table; ++p) {
            if (t[p] >= 0 || t[p] == GGML_FA_PAGE_SKIP) {
                continue;
            }
            const uint32_t i = -1 - t[p];
            if (i/wave_pages > cur) {
                w[1 + cur++] = (int32_t) p;
                GGML_ASSERT(cur == i/wave_pages && cur < n_wave);
            }
            t[p] = -1 - (int32_t) ring_page(l, i);
        }
        GGML_ASSERT(cur == n_wave - 1);
        w[1 + cur] = (int32_t) n_table;
    }
}

const ggml_fa_kv_stream * llama_kv_stream::fa_kv_stream(int32_t ikv) const {
    ggml_fa_kv_stream & d = fa_desc[ikv];
    d.ready    = ready(ikv);
    d.consumed = consumed(ikv);
    d.runs     = page_runs();
    if (has_waves()) {
        d.ready      = wave_flags;
        d.consumed   = wave_flags + wave_slots;
        d.n_waves    = n_waves();
        d.wave_slots = wave_slots;
        d.runs       = &wave_runs[ikv];
    }
    d.split    = split(ikv);
    if (sel_shared) {
        d.weights       = sel_shared + (size_t) ikv*n_pages;
        d.weights_ready = sel_ready + ikv;
    }
    return &d;
}

std::vector<llama_kv_stream::run> llama_kv_stream::runs(uint32_t n_kv) const {
    std::vector<run> res;
    for (uint32_t p = 0; p < std::min(n_kv/page_size, n_pages); ++p) {
        const int32_t slot = page_slot[p];
        if (slot < 0) {
            continue; // streamed, or a graph reserved before anything is resident
        }
        if (!res.empty() && res.back().page + res.back().n == p && res.back().slot + res.back().n == (uint32_t) slot) {
            res.back().n++;
        } else {
            res.push_back({ p, (uint32_t) slot, 1 });
        }
    }
    return res;
}

void llama_kv_stream::clear() {
    drain();
    sel_reset();

    page_slot.assign(n_pages, -1);
    slot_page.assign(n_slots, -1);
    page_ring.assign(n_pages, -1);
    page_idle.assign(n_pages, 0);
    dirty.assign(n_pages, 0);
    saved.assign(n_pages, 0);
    n_streamed = 0;
    layout_id++;
}

void llama_kv_stream::release_pool() {
    drain();
    for (uint32_t p = 0; p < n_pages; ++p) {
        if (page_slot[p] >= 0) {
            evict(p);
        }
    }
    if (backend) {
        ggml_backend_synchronize(backend);
    }
    page_ring.assign(n_pages, -1);
    page_idle.assign(n_pages, 0);
    n_streamed = 0;
    // the graphs reserved before the next ubatch count the measurement's scratch
    sel_reset();
    sel_active = sel_shared != nullptr;
    slots_buf.reset();
}

void llama_kv_stream::set_pool(uint32_t n_slots, uint32_t n_ring) {
    for (uint32_t p = 0; p < n_pages; ++p) {
        GGML_ASSERT(page_slot[p] < 0 && "llama_kv_stream: set_pool without release_pool");
    }
    this->n_slots = n_slots;
    slot_page.assign(n_slots, -1);
    layout_id++;

    // the slots hold the pages that stream, packed (see set_backend), or a whole layer for gathers
    if (!ring_packed()) {
        n_ring = n_pages;
    } else if (has_waves()) {
        n_ring = wave_pages*wave_slots;
    } else if (n_ring == 0) {
        n_ring = std::max<uint32_t>(1, n_pages > n_slots ? n_pages - n_slots : 1);
    }
    alloc_slots((int64_t) n_ring*page_size, false);

    LLAMA_LOG_DEBUG("%s: %u of %u pages resident, slots = %8.2f MiB\n", __func__, n_slots, n_pages,
            ggml_backend_buffer_get_size(slots_buf.get())/1024.0/1024.0);
}

void llama_kv_stream::drop_pool() {
    for (uint32_t p = 0; p < n_pages; ++p) {
        GGML_ASSERT(page_slot[p] < 0 && "llama_kv_stream: drop_pool without release_pool");
    }
    n_slots = 0;
    slot_page.clear();
    slots_buf.reset();
    layout_id++;
}

void llama_kv_stream::get_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, void * dst) {
    drain();
    if (backend) {
        ggml_backend_synchronize(backend);
    }

    const size_t row = row_size(ikv, is_v);
    ggml_tensor * pool = is_v ? layers[ikv].v : layers[ikv].k;

    for (uint32_t c = c0; c < c1; ) {
        const uint32_t page = c/page_size;
        const uint32_t n    = std::min(c1, (page + 1)*page_size) - c;
        char * out = (char *) dst + (size_t) (c - c0)*row;

        if (page_slot[page] >= 0) {
            ggml_backend_tensor_get(pool, out, (size_t) (page_slot[page]*page_size + c % page_size)*row, n*row);
        } else if (saved[page]) {
            memcpy(out, host(ikv, is_v, page) + (size_t) (c % page_size)*row, n*row);
        } else {
            memset(out, 0, n*row);
        }
        c += n;
    }
}

void llama_kv_stream::set_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, const void * src) {
    drain();
    sel_reset();
    if (backend) {
        ggml_backend_synchronize(backend);
    }

    const size_t row = row_size(ikv, is_v);
    ggml_tensor * pool = is_v ? layers[ikv].v : layers[ikv].k;

    for (uint32_t c = c0; c < c1; ) {
        const uint32_t page = c/page_size;
        const uint32_t n    = std::min(c1, (page + 1)*page_size) - c;
        const char * in = (const char *) src + (size_t) (c - c0)*row;

        if (page_slot[page] >= 0) {
            ggml_backend_tensor_set(pool, in, (size_t) (page_slot[page]*page_size + c % page_size)*row, n*row);
            dirty[page] = 1;
        } else {
            if (!saved[page]) {
                zero_host(page);
            }
            memcpy(host(ikv, is_v, page) + (size_t) (c % page_size)*row, in, n*row);
        }
        c += n;
    }
}

size_t llama_kv_stream_dev_free(ggml_backend_dev_t dev) {
#ifdef __linux__
    // amdgpu: what the card holds. HIP's own count shows a free at once, the card gives the memory back later
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (props.device_id) {
        const auto read_size = [&](const char * name) {
            unsigned long long v = 0;
            const std::string path = std::string("/sys/bus/pci/devices/") + props.device_id + "/" + name;
            if (FILE * f = fopen(path.c_str(), "r")) {
                if (fscanf(f, "%llu", &v) != 1) {
                    v = 0;
                }
                fclose(f);
            }
            return (size_t) v;
        };
        const size_t vram_total = read_size("mem_info_vram_total");
        const size_t vram_used  = read_size("mem_info_vram_used");
        if (vram_total > 0 && vram_used > 0) {
            return vram_total - std::min(vram_total, vram_used);
        }
    }
#endif
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return free;
}

void llama_kv_stream_wait_freed(ggml_backend_dev_t dev, size_t free_before, size_t n_freed) {
    static const int64_t max_us = [] { const char * e = getenv("LLAMA_KV_STREAM_FREE_WAIT"); return (e ? atoll(e) : 200)*1000; }();
    if (max_us <= 0 || n_freed == 0) {
        return;
    }
    // some slack: other processes use the device too, and the allocator rounds
    const size_t  want = free_before + n_freed - n_freed/8;
    const int64_t t0   = ggml_time_us();
    size_t        free = llama_kv_stream_dev_free(dev);
    while (free < want && ggml_time_us() - t0 < max_us) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        free = llama_kv_stream_dev_free(dev);
    }
    LLAMA_LOG_DEBUG("%s: %.0f MiB freed, %.0f MiB more reported free after %.1f ms\n", __func__, n_freed/1048576.0,
            ((double) free - (double) free_before)/1048576.0, (ggml_time_us() - t0)/1000.0);
}
