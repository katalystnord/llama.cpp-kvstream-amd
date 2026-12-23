// The page logic of --kv-stream (src/llama-kv-stream.cpp) without a GPU: the CPU stands in for the device, a copy engine
// with random delays for the DMA queue, and a function that reads every attended row the way the attention does for the
// graph. Random writes, trims, clears, pool resizes, state round trips and failed graphs run against a flat copy of the
// cache, for backends that read prefill pages in place and for backends that need gathers.
#include "llama-kv-stream.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

#undef NDEBUG
#include <cassert>

//
// the device: the CPU's, with a copy engine
//

static bool g_paged_prefill = true; // the attention takes paged K/V for prefill ubatches
static int  g_max_delay_us  = 0;    // of one copy

struct ggml_backend_copy_engine {
    struct copy { void * dst; const void * src; size_t size; int event; };

    std::vector<std::atomic<uint32_t>> events;
    std::vector<std::vector<uint64_t>> shared;
    std::deque<copy>        queue;
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    stop = false;
    std::thread             worker;

    explicit ggml_backend_copy_engine(int n_events) : events(n_events) {
        for (auto & e : events) {
            e = 1;
        }
        worker = std::thread([this]() {
            std::minstd_rand rng(1);
            for (;;) {
                copy c;
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv.wait(lock, [&]() { return stop || !queue.empty(); });
                    if (queue.empty()) {
                        return;
                    }
                    c = queue.front();
                    queue.pop_front();
                }
                if (c.event >= 0) {
                    events[c.event].store(1, std::memory_order_release);
                    continue;
                }
                if (g_max_delay_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % g_max_delay_us));
                }
                memcpy(c.dst, c.src, c.size);
            }
        });
    }

    void push(copy c) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push_back(c);
        }
        cv.notify_all();
    }
};

static const ggml_backend_copy_engine_i g_engine = {
    /* .init           = */ [](ggml_backend_dev_t, int n_events) { return new ggml_backend_copy_engine(n_events); },
    /* .free           = */ [](ggml_backend_copy_engine_t ce) {
        {
            std::lock_guard<std::mutex> lock(ce->mtx);
            ce->stop = true;
        }
        ce->cv.notify_all();
        ce->worker.join();
        delete ce;
    },
    /* .alloc_shared   = */ [](ggml_backend_copy_engine_t ce, size_t size) -> void * {
        ce->shared.emplace_back(size/sizeof(uint64_t) + 1, 0);
        return ce->shared.back().data();
    },
    /* .copy_to_device = */ [](ggml_backend_copy_engine_t ce, void * dst, const void * src, size_t size) { ce->push({ dst, src, size, -1 }); },
    /* .record         = */ [](ggml_backend_copy_engine_t ce, int i) {
        ce->events[i].store(0, std::memory_order_release);
        ce->push({ nullptr, nullptr, 0, i });
    },
    /* .done           = */ [](ggml_backend_copy_engine_t ce, int i) { return ce->events[i].load(std::memory_order_acquire) == 1; },
    /* .copy_to_host   = */ [](ggml_backend_t, void * dst, const void * src, size_t size) {
        memcpy(dst, src, size);
        return true;
    },
};

struct fake_device {
    ggml_backend_dev_t    cpu     = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0); // opens no GPU
    ggml_backend_t        cpu_be  = ggml_backend_dev_init(cpu, nullptr);
    ggml_backend_reg      reg     = *ggml_backend_dev_backend_reg(cpu);
    ggml_backend_device   dev     = *cpu;
    ggml_backend          backend = *cpu_be;

    fake_device() {
        reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            static const auto get = []() -> const ggml_backend_copy_engine_i * { return &g_engine; };
            static const ggml_backend_copy_engine_get_iface_t fn = get;
            return strcmp(name, "ggml_backend_copy_engine") == 0 ? (void *) fn : nullptr;
        };
        dev.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
            return op->op != GGML_OP_FLASH_ATTN_EXT || g_paged_prefill || op->src[0]->ne[1] <= llama_kv_stream::decode_max_tokens;
        };
        // moves on the backend's stream are synchronous here, so an event has always happened
        dev.iface.event_new         = [](ggml_backend_dev_t dev) { return new ggml_backend_event { dev, nullptr }; };
        dev.iface.event_free        = [](ggml_backend_dev_t, ggml_backend_event_t event) { delete event; };
        dev.iface.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t) {};
        backend.iface.event_record  = [](ggml_backend_t, ggml_backend_event_t) {};
        dev.reg        = &reg;
        backend.device = &dev;
    }
    ~fake_device() { ggml_backend_free(cpu_be); }
};

//
// the cache: layers of a pool, and a flat reference
//

static constexpr int64_t  n_embd  = 512; // two KV heads
static constexpr uint32_t page    = llama_kv_stream::page_size;

struct cache {
    fake_device & device;
    const uint32_t n_layer, n_pages;

    ggml_context_ptr                    ctx;
    ggml_backend_buffer_ptr             buf;
    std::vector<llama_kv_stream::layer> layers;
    std::unique_ptr<llama_kv_stream>    stream;

    std::vector<uint32_t> version; // [cell] of the row the cell holds, 0: never written
    uint32_t n_used = 0;
    uint32_t n_ver  = 0;

    cache(fake_device & device, uint32_t n_layer, uint32_t n_pages, uint32_t n_slots) :
            device(device), n_layer(n_layer), n_pages(n_pages), version(n_pages*page, 0) {
        ggml_init_params params = { 2*n_layer*ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        for (uint32_t il = 0; il < n_layer; ++il) {
            // the pool's tensors have room for every page; a resize only changes their shape
            layers.push_back({ ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, n_embd, n_pages*page),
                               ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_embd, n_pages*page) });
        }
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(&device.dev)));
        assert(buf);
        shape(n_slots);
        stream = std::make_unique<llama_kv_stream>(layers, n_slots, 0, n_pages*page, &device.dev, false);
        stream->set_backend(&device.backend, 4);
        assert(stream->paged_prefill() == g_paged_prefill);
    }

    void shape(uint32_t n_slots) {
        ggml_backend_buffer_clear(buf.get(), 0xee);
        for (auto & l : layers) {
            for (ggml_tensor * t : { l.k, l.v }) {
                t->ne[1] = (int64_t) n_slots*page;
                t->nb[2] = t->nb[3] = t->nb[1]*t->ne[1];
            }
        }
    }

    void resize(uint32_t n_slots) {
        stream->release_pool();
        shape(n_slots);
        stream->set_pool(n_slots);
    }

    // a row's bytes: finite q8_0/q4_0 blocks that tell layer, K or V, cell and version apart
    static void fill(ggml_tensor * t, uint32_t il, bool is_v, uint32_t cell, uint32_t ver, char * out) {
        const size_t bs = ggml_type_size(t->type);
        for (size_t b = 0; b < t->nb[1]/bs; ++b) {
            const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f/128);
            memcpy(out + b*bs, &one, sizeof(one));
            const uint32_t id[4] = { il*2 + is_v + 1, cell, ver, (uint32_t) b };
            memcpy(out + b*bs + sizeof(one), id, sizeof(id));
            memset(out + b*bs + sizeof(one) + sizeof(id), 0x11, bs - sizeof(one) - sizeof(id));
        }
    }

    bool same(uint32_t il, bool is_v, uint32_t cell, const char * got) const {
        ggml_tensor * t = is_v ? layers[il].v : layers[il].k;
        std::vector<char> want(t->nb[1], 0);
        if (version[cell]) {
            fill(t, il, is_v, cell, version[cell], want.data());
        }
        return memcmp(want.data(), got, want.size()) == 0;
    }

    template <typename F> static void wait(F cond) {
        const int64_t t0 = ggml_time_us();
        while (!cond()) {
            std::this_thread::yield();
            assert(ggml_time_us() - t0 < 10*1000*1000);
        }
    }

    static uint32_t load(const uint32_t * p) { return reinterpret_cast<const std::atomic<uint32_t> *>(p)->load(std::memory_order_acquire); }
    static void store(uint32_t * p, uint32_t v) { reinterpret_cast<std::atomic<uint32_t> *>(p)->store(v, std::memory_order_release); }

    // what the graph of the prepared ubatch does: layer by layer, store the new rows, then read every attended one
    void graph(const std::vector<uint32_t> & cells, uint32_t n_kv) {
        const bool gather = cells.size() > llama_kv_stream::decode_max_tokens && !stream->paged_prefill();

        const int32_t n_waves = stream->n_waves();
        const int64_t nc = std::max<int64_t>(n_kv/page - stream->split_pages() + (n_waves > 0 ? 1 + n_waves : 0), 3);
        ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ictx { ggml_init(params) };
        ggml_tensor * input = ggml_new_tensor_2d(ictx.get(), GGML_TYPE_I32, nc, 1 + n_layer);
        ggml_backend_buffer_ptr ibuf { ggml_backend_alloc_ctx_tensors_from_buft(ictx.get(), ggml_backend_cpu_buffer_type()) };
        const int32_t * table = nullptr;
        uint32_t tag = 0, split_tag = 0, sel_tag = 0;
        n_skipped = 0;
        if (!gather) {
            stream->set_input(input, n_kv);
            tag       = ((int32_t *) input->data)[0];
            split_tag = ((int32_t *) input->data)[1];
            sel_tag   = ((int32_t *) input->data)[2];
        }

        for (uint32_t il = 0; il < n_layer; ++il) {
            for (bool is_v : { false, true }) {
                ggml_tensor * t = is_v ? layers[il].v : layers[il].k;
                for (uint32_t c : cells) {
                    fill(t, il, is_v, c, version[c], (char *) t->data + stream->row(c)*t->nb[1]);
                }
            }

            const ggml_fa_split * split = stream->split(il);
            if (stream->split_pages() > 0) {
                store(split->q_ready, split_tag);
            }

            if (gather) {
                for (const auto & r : stream->runs(n_kv)) {
                    for (bool is_v : { false, true }) {
                        const ggml_tensor * t = is_v ? layers[il].v : layers[il].k;
                        const ggml_tensor * s = is_v ? stream->slot_v(il) : stream->slot_k(il);
                        memcpy((char *) s->data + r.page*page*t->nb[1], (const char *) t->data + r.slot*page*t->nb[1], r.n*page*t->nb[1]);
                    }
                }
            } else {
                table = (const int32_t *) input->data + (1 + il)*nc;
            }
            const ggml_fa_kv_stream * fa = stream->fa_kv_stream(il);
            assert(fa->n_waves == n_waves);
            if (stream->synced() && n_waves == 0) {
                wait([&]() { return load(stream->ready(il)) >= n_tag; });
                assert(gather || tag == n_tag);
            }

            if (stream->selects()) {
                check_selection(il, table, n_kv/page);
            }
            // waves: the ranges after the table cover it, and each one's ring pages are in the slot of its number
            const uint32_t n_table = n_kv/page - stream->split_pages();
            const uint32_t slots   = stream->ring_slots();
            const uint32_t w_pages = stream->n_ring()/slots;
            int32_t  wave = -1;
            uint32_t end  = 0; // first table entry after the wave
            uint32_t number = 0;
            const auto next_wave = [&]() {
                if (wave >= 0) {
                    store(fa->consumed + number % slots, number + 1);
                }
                if (++wave < n_waves) {
                    number = (uint32_t) table[n_table] + wave;
                    assert(wave > 0 || number == n_wave_next);
                    assert((uint32_t) table[n_table + 1 + wave] > end);
                    end = table[n_table + 1 + wave];
                    wait([&]() { return (int32_t) (load(fa->ready + number % slots) - (number + 1)) >= 0; });
                    n_wave_next++;
                }
            };
            uint32_t n_stream = 0;
            for (uint32_t p = stream->split_pages(); p < n_kv/page; ++p) {
                if (n_waves > 0 && p - stream->split_pages() == end) {
                    next_wave();
                    assert(wave < n_waves);
                }
                if (n_waves > 0 && table[p - stream->split_pages()] < 0 && table[p - stream->split_pages()] != GGML_FA_PAGE_SKIP) {
                    assert((uint32_t) (-1 - table[p - stream->split_pages()])/w_pages == number % slots);
                }
                if (!gather) {
                    n_stream += table[p - stream->split_pages()] < 0 && table[p - stream->split_pages()] != GGML_FA_PAGE_SKIP;
                }
                if (!gather && !used(p)) {
                    // masked: not streamed (a skipping ubatch may skip it), and a row that exists
                    assert(table[p] == GGML_FA_PAGE_SKIP || (table[p] >= 0 && table[p] < (int32_t) stream->n_pool()));
                    if (stream->selects()) {
                        stream->fa_kv_stream(il)->weights[p] = 0.0f;
                    }
                    continue;
                }
                const bool skip = !gather && table[p - stream->split_pages()] == GGML_FA_PAGE_SKIP;
                assert(!skip || stream->selects());
                if (stream->selects()) {
                    fa->weights[p] = skip ? -1.0f : weight(il, p);
                }
                if (skip) {
                    n_skipped++;
                    continue;
                }
                for (bool is_v : { false, true }) {
                    const ggml_tensor * t = is_v ? layers[il].v : layers[il].k;
                    const ggml_tensor * s = is_v ? stream->slot_v(il) : stream->slot_k(il);
                    const char * base;
                    if (gather) {
                        base = (const char *) s->data + p*page*t->nb[1];
                    } else {
                        const int32_t e = table[p - stream->split_pages()];
                        base = e >= 0 ? (const char *) t->data + e*page*t->nb[1] : (const char *) s->data + (-1 - e)*page*t->nb[1];
                    }
                    for (uint32_t c = p*page; c < std::min((p + 1)*page, n_used); ++c) {
                        if (!same(il, is_v, c, base + (c % page)*t->nb[1])) {
                            fprintf(stderr, "layer %u %s cell %u: wrong row (%u tokens, %s)\n", il, is_v ? "V" : "K", c,
                                    (uint32_t) cells.size(), gather ? "gather" : "paged");
                            abort();
                        }
                    }
                }
            }
            if (stream->split_pages() > 0) {
                wait([&]() { return load(split->out_ready) >= split_tag; });
            }
            if (n_waves > 0) {
                assert(wave == n_waves - 1 && end == n_table);
                next_wave();
            }
            assert(gather || (n_stream > 0) == stream->synced());
            if (!gather && !stream->selects()) {
                // the page runs of prefill: every used page once, where the table says it is
                std::vector<uint8_t> covered(n_kv/page, 0);
                for (int32_t i = 0; cells.size() > llama_kv_stream::decode_max_tokens && i < fa->runs->n && stream->split_pages() == 0; ++i) {
                    const auto & r = fa->runs->runs[i];
                    if (n_waves > 0 && !r.pool) {
                        // a run is in one wave, the one that holds its pages
                        assert(r.wave < n_waves && (r.wave == 0 || r.page >= table[n_table + r.wave]) &&
                                r.page + r.n <= table[n_table + 1 + r.wave]);
                    }
                    for (int32_t j = 0; j < r.n; ++j) {
                        assert(!covered[r.page + j]);
                        covered[r.page + j] = 1;
                        const int32_t e = table[r.page + j];
                        assert(e == (r.pool ? r.pos + j : -1 - (r.pos + j)));
                    }
                }
                for (uint32_t p = 0; p < n_kv/page && stream->split_pages() == 0 && cells.size() > llama_kv_stream::decode_max_tokens; ++p) {
                    assert(covered[p] || !used(p));
                }
            }
            if (stream->selects() && measures) {
                store(fa->weights_ready, sel_tag);
            }
            if (stream->synced() && n_waves == 0) {
                store(stream->consumed(il), n_tag);
            }
        }
    }

    // conversations: which of two each cell belongs to, and which the ubatch is of (bits)
    std::vector<uint8_t> owner = std::vector<uint8_t>(n_pages*page, 0);
    uint8_t              who   = 1;

    bool used(uint32_t p) const {
        for (uint32_t c = p*page; c < std::min((p + 1)*page, n_used); ++c) {
            if (owner[c] & who) {
                return true;
            }
        }
        return false;
    }

    // page selection
    uint32_t w_seed    = 0;    // the attention's taste
    bool     measures  = true; // false: the weights never arrive
    uint32_t n_skipped = 0;    // table entries in the last graph
    std::vector<uint8_t> known = std::vector<uint8_t>(64, 0); // [page] of the conversations of that read
    std::vector<float> seen = std::vector<float>(64*64, 0.0f); // [layer][page] weights of the last full read

    uint32_t favorite  = UINT32_MAX; // the heaviest page

    float weight(uint32_t il, uint32_t p) const { return p == favorite ? 2.0f : ((p*7919 + il*104729 + w_seed*15485863) % 10007)/10007.0f; }

    // a skipping ubatch attends the pool, and of the other pages the ones that weighed most in the last full read
    void check_selection(uint32_t il, const int32_t * table, uint32_t n) {
        float worst_in = INFINITY, best_out = -INFINITY;
        uint32_t n_in = 0, n_out = 0;
        for (uint32_t p = 0; p < n; ++p) {
            if (!used(p)) {
                seen[il*64 + p] = table[p] < 0 ? seen[il*64 + p] : 0.0f; // weighs nothing in this read
                continue;
            }
            if (table[p] == GGML_FA_PAGE_SKIP) {
                assert(known[p]);
                best_out = std::max(best_out, seen[il*64 + p]);
                n_out++;
            } else if (table[p] < 0) {
                worst_in = std::min(worst_in, seen[il*64 + p]);
                n_in++;
            }
        }
        if (n_out > 0) {
            assert(n_in == 4 && worst_in >= best_out);
        } else {
            for (uint32_t p = 0; p < n; ++p) {
                known[p] = used(p);
                seen[il*64 + p] = used(p) ? weight(il, p) : 0.0f;
            }
        }
    }

    uint32_t n_wave_next = 0; // the number the next wave has to have
    uint32_t n_tag = 0; // ubatches that streamed, as the stream counts them

    // write n tokens after the used cells; run = false: the graph fails and its cells are removed again
    void ubatch(uint32_t n, bool run, const std::function<bool(uint32_t)> & visible) {
        assert(n_used + n <= n_pages*page);
        std::vector<uint32_t> cells(n);
        for (uint32_t i = 0; i < n; ++i) {
            cells[i] = n_used + i;
        }
        const uint32_t n_kv = GGML_PAD(n_used + n, page);
        for (uint32_t c : cells) {
            owner[c] = who;
        }
        n_used += n; // the cells are taken before the pages are placed
        stream->prepare(cells, n_kv, visible, [&](uint32_t p) { return used(p); });
        n_used -= n;
        n_tag += stream->synced();
        if (!run) {
            n_wave_next += n_layer*stream->n_waves();
            stream->cancel();
            return;
        }
        for (uint32_t c : cells) {
            version[c] = ++n_ver;
        }
        n_used += n;
        graph(cells, n_kv);
    }
};

static bool all_visible(uint32_t) { return true; }

static void test_random(fake_device & device, uint32_t seed, bool paged, int n_steps, bool resizes, bool chats) {
    g_paged_prefill = paged;
    std::mt19937 rng(seed);
    cache c(device, 5, 24, 9);

    for (int i = 0; i < n_steps; ++i) {
        while (c.n_used < 12*page) {
            c.ubatch(512, true, all_visible); // deep enough for pages to stream
        }
        const uint32_t room = c.n_pages*page - c.n_used;
        const uint32_t what = rng() % 100;
        c.w_seed = rng() % 50;
        if (chats && rng() % 10 == 0) {
            c.who = 1 + rng() % 3;
        }
        if (what < 60) {
            const uint32_t n = 1 + rng() % 6;
            if (n <= room) c.ubatch(n, true, all_visible);
        } else if (what < 80) {
            const uint32_t n = 100 + rng() % 412;
            if (n <= room) c.ubatch(n, true, all_visible);
        } else if (what < 86) {
            // the failed ubatch's cells are free again; the rows it would have written keep what they had
            const uint32_t n = rng() % 2 ? 3 : 300;
            if (n <= room) c.ubatch(n, false, all_visible);
        } else if (what < 93) {
            c.n_used -= std::min<uint32_t>(c.n_used, rng() % (rng() % 8 ? 900 : 5000));
        } else if (what < 94) {
            c.stream->clear();
            std::fill(c.version.begin(), c.version.end(), 0);
            c.n_used = 0;
        } else if (what < 97 && resizes) {
            c.resize(4 + rng() % (rng() % 4 ? 8 : 20));
        } else if (c.n_used > 0) {
            // state: read some rows, write others
            const uint32_t il = rng() % c.n_layer;
            const uint32_t c0 = rng() % c.n_used;
            const uint32_t c1 = c0 + 1 + rng() % std::min(c.n_used - c0, 700u);
            for (bool is_v : { false, true }) {
                const size_t row = (is_v ? c.layers[il].v : c.layers[il].k)->nb[1];
                std::vector<char> rows((c1 - c0)*row);
                c.stream->get_rows(il, is_v, c0, c1, rows.data());
                for (uint32_t x = c0; x < c1; ++x) {
                    assert(c.same(il, is_v, x, rows.data() + (x - c0)*row));
                }
            }
            for (uint32_t x = c0; x < c1; ++x) {
                c.version[x] = ++c.n_ver;
            }
            for (uint32_t l = 0; l < c.n_layer; ++l) {
                for (bool is_v : { false, true }) {
                    ggml_tensor * t = is_v ? c.layers[l].v : c.layers[l].k;
                    std::vector<char> rows((c1 - c0)*t->nb[1]);
                    for (uint32_t x = c0; x < c1; ++x) {
                        cache::fill(t, l, is_v, x, c.version[x], rows.data() + (x - c0)*t->nb[1]);
                    }
                    c.stream->set_rows(l, is_v, c0, c1, rows.data());
                }
            }
        }
    }
    printf("  seed %u, %s prefill: %d steps, %u ubatches streamed\n", seed, paged ? "paged" : "gathered", n_steps, c.n_tag);
}

// the CPU's part of split attention has no mask: it takes only pages every query token may see
static void test_split(fake_device & device) {
    g_paged_prefill = true;
    setenv("LLAMA_KV_SPLIT", "0.5", 1);
    setenv("LLAMA_KV_SPLIT_THREADS", "2", 1);
    {
        cache c(device, 3, 24, 9);
        for (int i = 0; i < 11; ++i) {
            c.ubatch(512, true, all_visible);
        }
        c.ubatch(1, true, all_visible); // 23 pages, 9 resident
        assert(c.stream->split_pages() == 7);
        c.ubatch(1, true, [](uint32_t p) { return p < 3; });
        assert(c.stream->split_pages() == 3);
        c.ubatch(1, true, [](uint32_t p) { return p != 0; });
        assert(c.stream->split_pages() == 0);
        c.ubatch(1, false, all_visible); // a graph that never hands over Q
        c.ubatch(1, true, all_visible);
        assert(c.stream->split_pages() == 7);
    }
    unsetenv("LLAMA_KV_SPLIT");
    printf("  split attention: ok\n");
}

// page selection: which ubatches skip pages, and which pages (check_selection)
static void test_select(fake_device & device) {
    g_paged_prefill = true;
    setenv("LLAMA_KV_STREAM_SELECT", "4", 1);
    setenv("LLAMA_KV_STREAM_SELECT_EVERY", "4", 1);
    {
        cache c(device, 5, 24, 9);
        const auto step = [&](uint32_t n) {
            c.w_seed++;
            c.ubatch(n, true, all_visible);
            return c.n_skipped > 0;
        };
        assert(!step(1) && !c.stream->selects()); // everything is resident
        for (int i = 0; i < 10; ++i) {
            assert(!step(512)); // prefill reads every page
            assert(!c.stream->selects());
        }
        // 21 pages, 9 resident: a full read, then three ubatches of 4 streamed pages
        const auto cycle = [&]() {
            for (int i = 0; i < 4; ++i) {
                assert(step(1 + i) == (i > 0));
                assert(c.stream->selects());
            }
        };
        cycle();
        cycle();
        assert(!step(1) && step(1));
        c.ubatch(1, false, all_visible); // a graph that never ran
        cycle();
        assert(!step(1) && step(1));
        assert(!step(9) && !c.stream->selects() && step(1)); // a long draft: every page, the choice stays
        assert(!step(100)); // prefill
        cycle();
        assert(!step(1) && step(2));
        c.n_used -= 2; // rejected drafts
        assert(step(1));
        c.n_used -= 2*page; // another text
        cycle();
        assert(!step(1) && step(1));
        c.resize(8);
        cycle();
        c.measures = false; // the weights did not arrive: read every page again
        assert(!step(1) && !step(1) && !step(1));
        c.measures = true;
        cycle();
        // the pool's oldest page is the heaviest and leaves between two full reads: it has to stream from then on
        for (int i = 0; i < 2; ++i) {
            assert(!step(GGML_PAD(c.n_used + 12, page) - 2 - c.n_used)); // two cells before the end of a page
            c.favorite = c.stream->runs(GGML_PAD(c.n_used, page)).front().page;
            assert(!step(1) && step(1) && step(1) && step(1)); // the third starts a page (check_selection)
            c.favorite = UINT32_MAX;
        }
        c.resize(18); // no more than 4 pages stream: nothing to choose
        for (int i = 0; i < 6; ++i) {
            assert(!step(1) && c.stream->synced());
        }
    }
    unsetenv("LLAMA_KV_STREAM_SELECT");
    unsetenv("LLAMA_KV_STREAM_SELECT_EVERY");
    printf("  page selection: ok\n");
}

// two conversations: the pages of the idle one do not stream, and give up their slots
static void test_idle(fake_device & device) {
    g_paged_prefill = true;
    cache c(device, 3, 24, 9);
    const auto fill = [&](uint8_t who, int n) {
        c.who = who;
        for (int i = 0; i < n; ++i) {
            c.ubatch(256, true, all_visible);
        }
    };
    fill(1, 7);
    fill(2, 8);
    c.ubatch(1, true, all_visible); // 9 pages of the second: all resident, nothing of the first streams
    assert(!c.stream->synced());
    c.who = 1; // back to the first: its 7 pages come back a few at a time, then nothing streams
    c.ubatch(1, true, all_visible);
    assert(c.stream->synced());
    c.ubatch(1, true, all_visible);
    assert(!c.stream->synced());
    c.who = 3; // both at once: 16 pages
    c.ubatch(2, true, all_visible);
    assert(c.stream->synced());
    // with page selection: the other conversation's pages were not measured, so it starts with a full read
    setenv("LLAMA_KV_STREAM_SELECT", "4", 1);
    {
        cache d(device, 3, 48, 9);
        for (int i = 0; i < 40; ++i) {
            d.who = i < 20 ? 1 : 2;
            d.ubatch(256, true, all_visible);
        }
        const auto skips = [&](uint8_t who) {
            d.who = who;
            d.ubatch(1, true, all_visible);
            return d.n_skipped > 0;
        };
        assert(!skips(2) && skips(2) && skips(2));
        assert(!skips(1) && skips(1) && skips(1));
        assert(!skips(3) && skips(3) && skips(1) && skips(2));
    }
    unsetenv("LLAMA_KV_STREAM_SELECT");
    printf("  idle conversations: ok\n");
}

static void test_budget(fake_device & device) {
    g_paged_prefill = true;
    cache c(device, 4, 24, 9);
    const auto ok = [&](uint32_t n_ubatch, size_t decode) {
        try {
            c.stream->check_budget(n_ubatch, decode);
            return true;
        } catch (const std::exception &) {
            return false;
        }
    };
    assert(ok(512, 0));
    assert(ok(1792, 0));   // 7 pages from any cell on touch 8, one to spare
    assert(!ok(2048, 0));
    const size_t page_pool = 4*page*(c.layers[0].k->nb[1] + c.layers[0].v->nb[1]);
    const size_t need      = 8*page_pool + 16*c.stream->ring_page_size();
    assert(ok(512, need));
    assert(!ok(512, need - 1));
    {
        // waves: the ring is all the budget holds beside the pool, whatever the context
        setenv("LLAMA_KV_STREAM_WAVE", "2,4", 1);
        cache w(device, 4, 24, 9);
        unsetenv("LLAMA_KV_STREAM_WAVE");
        assert(w.stream->has_waves() && w.stream->n_ring() == 8 && w.stream->ring_size() == 8*page_pool/4);
        w.stream->check_budget(512, 8*page_pool + w.stream->ring_size());
        bool thrown = false;
        try {
            w.stream->check_budget(512, 8*page_pool + w.stream->ring_size() - 1);
        } catch (const std::exception &) {
            thrown = true;
        }
        assert(thrown);
    }
    printf("  budgets: ok\n");
}

// random runs with waves: from slots that hold more than a layer streams to many waves per layer
static void test_waves(fake_device & device, uint32_t seed) {
    static const char * shapes[] = { "1,2", "2,4", "3,2", "5,8", "24,2", "4,4" };
    setenv("LLAMA_KV_STREAM_WAVE", shapes[seed % 6], 1);
    if (seed % 2) {
        setenv("LLAMA_KV_STREAM_SELECT", "4", 1);
        setenv("LLAMA_KV_STREAM_SELECT_EVERY", "3", 1);
    }
    g_max_delay_us = seed % 3 == 0 ? 0 : 40;
    printf("  waves %s%s:", shapes[seed % 6], seed % 2 ? ", page selection" : "");
    test_random(device, seed, true, 400, true, seed % 4 < 2);
    unsetenv("LLAMA_KV_STREAM_WAVE");
    unsetenv("LLAMA_KV_STREAM_SELECT");
    unsetenv("LLAMA_KV_STREAM_SELECT_EVERY");
}

// an argument runs one part: base, or the seed of a random run (1 to 6, 11 to 14 with page selection, 21 to 32 with waves)
int main(int argc, char ** argv) {
    const uint32_t only = argc > 1 ? atoi(argv[1]) : 0;
    setenv("LLAMA_KV_STREAM_TIMEOUT", "10", 1);
    ggml_time_init();
    fake_device device;

    if (only == 0) {
        test_budget(device);
        test_split(device);
        test_select(device);
        test_idle(device);
        // and the same with waves
        setenv("LLAMA_KV_STREAM_WAVE", "3,2", 1);
        test_split(device);
        test_select(device);
        test_idle(device);
        unsetenv("LLAMA_KV_STREAM_WAVE");
    }
    if (argc > 1 && only == 0) {
        printf("all ok\n");
        return 0;
    }
    for (uint32_t seed = only ? only : 1; seed <= (only ? std::min(only, 6u) : 6u); ++seed) {
        g_max_delay_us = seed % 3 == 0 ? 400 : seed % 3 == 1 ? 0 : 40;
        for (bool paged : { true, false }) {
            test_random(device, seed, paged, 400, true, seed % 2 == 0);
        }
    }
    for (uint32_t seed = only ? std::max(only, 21u) : 21; seed <= (only ? only : 32u); ++seed) {
        test_waves(device, seed);
    }
    // the same with page selection
    setenv("LLAMA_KV_STREAM_SELECT", "4", 1);
    setenv("LLAMA_KV_STREAM_SELECT_EVERY", "3", 1);
    for (uint32_t seed = only ? std::max(only, 11u) : 11; seed <= (only ? std::min(only, 14u) : 14u); ++seed) {
        g_max_delay_us = seed % 2 ? 40 : 0;
        for (bool paged : { true, false }) {
            test_random(device, seed, paged, 400, true, seed % 2 == 0);
        }
    }
    printf("all ok\n");
    return 0;
}
