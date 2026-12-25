#pragma once

#include "ggml-backend.h"
#include "ggml-copy-engine.h"
#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// KV streaming [EXPERIMENTAL]
//
// The attention layers of one sequence keep their K/V rows in pages of page_size cells. A device pool (the KV cache
// tensors, shrunk to n_slots pages) holds the resident pages, and pinned host memory holds the pages that have left the
// pool. Pages are assigned to pool slots on demand: the pages a ubatch writes are always resident, free slots are
// filled, and the oldest page is evicted when a written page needs a slot. A page is written back to the host when it
// is evicted, and read back if it gets a slot again. These page moves are asynchronous copies on the compute backend's
// stream, so they are ordered with the graphs that read and write the pool.
//
// Attended pages that are not resident stream in every ubatch: a copy engine (ggml-copy-engine.h) copies them from the
// host store into one of two device slots per layer (alternating by layer), beside the compute stream. A copier thread
// queues each layer's copies once the slot's previous reader has released it, and a publisher thread sets the layer's
// ready flag when they have landed; the attention waits for the flag and releases the slot (ggml_flash_attn_ext_set_kv_stream, SYNC).
//
// Decode ubatches (up to decode_max_tokens, the paged decode kernel) read resident pages from the pool and streamed pages from the
// slot through a page table (ggml_flash_attn_ext_set_kv_stream, PAGES); streamed pages are packed at the start of the slot. So do
// larger ubatches if the backend's attention takes paged K/V for them (paged_prefill()); otherwise they attend the slot
// as a contiguous copy of the whole layer for the stock kernels: streamed pages are copied to their logical place by the
// copy engine, resident pages by the graph.
//
// Between decode ubatches the host samples and drafts while the copy engine would idle, so after a decode ubatch the
// copier prefetches the first two layers of the next one: the same streamed pages into the two slots, once their last
// readers released them. They are published only when the next ubatch streams exactly the same copies (pages move
// about once per page of tokens); otherwise they are copied again over the prefetched data.
//
// Waves (LLAMA_KV_STREAM_WAVE=pages[,slots], off by default): the two slots above each hold everything a layer streams, an
// eighth of all streamed pages with 16 layers, and that memory is missing in the pool. With waves there is one small ring
// of `slots` slots (a power of two, default 4) of `pages` pages for all layers. A layer's streamed pages are cut into waves of one slot
// each, the attention takes one wave after the other (ggml_flash_attn_ext_set_kv_stream, WAVES), and the copier refills a
// slot as soon as it is released. Waves are numbered through all layers and ubatches; wave w uses slot w % slots, and the
// flags are per slot. Only when prefill reads the pages in place (gathers need a whole layer at once).
//
// Debug: LLAMA_KV_STREAM_DEBUG=rotate (when the pool holds the whole context) moves every resident page through host
// memory into a rotated slot before every ubatch.
//
// Split attention (LLAMA_KV_SPLIT=auto or a fixed fraction, off by default): in decode ubatches the CPU attends over the oldest pages
// that are not resident, in place in the host store, instead of streaming them; they are the first n_split pages of the
// layer, one contiguous block per layer. The page table then starts after them, and each layer's attention hands Q to
// the CPU worker and merges its output and log-sum-exp (ggml_flash_attn_ext_set_kv_stream, SPLIT). The CPU's share is a fraction
// of the pages that would stream: fixed, or with auto found by measuring: starting from 0 (no split), a larger share is
// kept only while it makes decode ubatches faster, so a machine where the split does not pay stays at 0. Nothing
// splits while every attended page is resident. LLAMA_KV_SPLIT_THREADS sets the CPU threads (default: two thirds of
// the hardware threads).
//
// Page selection (LLAMA_KV_STREAM_SELECT=N, off by default, approximate): decode ubatches of up to select_max_tokens
// stream only N of the pages that are not resident, each layer its own: the ones that got the most attention the last
// time every page was read. That full read is the first such ubatch and then every LLAMA_KV_STREAM_SELECT_EVERY-th
// (default 16), and the attention itself measures the weights (ggml_flash_attn_ext_set_kv_stream, SELECT). The other
// pages are not attended in between, so a page that becomes important is missed until the next full read. Longer drafts
// read every page but are not measured. Prefill, a jump back in the cache, another conversation, a resize or a state restore
// makes the next one a full read. Not combined with split attention. The log reports how much of each full read's attention the pages
// chosen before it held.
//
// Stalls: every wait of the copy queue is bounded (LLAMA_KV_STREAM_TIMEOUT seconds, default 30) and aborts with the queue
// state; the attention's waits trap after 60 s.
// what one layer attends in a graph (llama_kv_cache::get_kv_stream_attn)
struct llama_kv_stream_attn {
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;

    // ggml_flash_attn_ext_set_kv_stream: the input's page table row (the layer's table, -1 when attending a gather), the
    // pages it holds, the layer's addresses and what the op uses of them (0: nothing, attend K/V as they are)
    int32_t                    table   = -1;
    int32_t                    n_pages = 0;
    const ggml_fa_kv_stream *  fa      = nullptr;
    uint32_t                   flags   = 0;

    // when pages stream: the layer's device slot, which holds them (the ring)
    ggml_tensor * ring        = nullptr;
    int64_t       ring_v_offs = 0;

    // split attention: the CPU attends the first split_rows K/V rows (the page table starts after them); the graph sets
    // the attention scale
    ggml_fa_split * split      = nullptr;
    int64_t         split_rows = 0;
};

class llama_kv_stream {
public:
    static constexpr uint32_t page_size = 256;

    // ubatches up to this size (decode and speculative verification, also n-gram drafts) take the backend's paged decode
    // attention; larger ones also get the page runs, for the chunked paged prefill. On the RX 9070 XT the decode kernel's
    // row tiles are the faster of the two up to 96 query tokens (at 64k: 2.3x at 17, 1.2x at 65, 1.1x at 96) and the
    // slower from 128.
    static constexpr uint32_t decode_max_tokens = 96;

    // page selection: the largest ubatch the backend's attention measures pages for
    static constexpr uint32_t select_max_tokens = 8;

    // pool tensors of one layer: [n_embd_gqa, n_slots*page_size]
    struct layer {
        ggml_tensor * k;
        ggml_tensor * v;
    };

    // a run of logical pages held by consecutive pool slots
    struct run {
        uint32_t page;
        uint32_t slot;
        uint32_t n;
    };

    // n_slots: the initial (prefill) pool; n_slots_decode: the pages the decode budget holds, 0 without one
    // no_alloc: size the buffers only (memory fitting), as the cache does
    llama_kv_stream(const std::vector<layer> & layers, uint32_t n_slots, uint32_t n_slots_decode, uint32_t kv_size,
            ggml_backend_dev_t dev, bool no_alloc);
    ~llama_kv_stream();

    // pool pages that fit in `bytes` when each cell takes bytes_per_cell (K and V of every layer)
    static uint32_t slots_for(size_t bytes, size_t bytes_per_cell);

    ggml_backend_dev_t device() const { return dev; }

    // the backend whose stream runs the graphs: page moves are queued on it
    // n_head: query heads, to check whether the backend's attention takes paged K/V for prefill ubatches too
    void set_backend(ggml_backend_t backend, int64_t n_head);


    // prefill ubatches read the pages through the page table like decode, instead of attending a gather
    bool paged_prefill() const { return prefill_paged; }

    // the attended pages of the current ubatch as runs of consecutive pool or ring pages
    const ggml_fa_page_runs * page_runs() const { return &runs_desc; }

    // throws if the pool cannot hold a ubatch, or the decode budget (0: none) a full context
    void check_budget(uint32_t n_ubatch, size_t size_decode) const;

    // before a ubatch writes `cells`, with [0, n_kv) attended: place the pages, and queue the copies of the streamed ones
    // visible(page): every query token of the ubatch may attend every cell of the page (split attention has no mask)
    // used(page): some query token may attend some cell of the page. The others (idle conversations, empty cells) are
    // masked: they do not stream, and they are the first to leave the pool
    void prepare(const std::vector<uint32_t> & cells, uint32_t n_kv, const std::function<bool(uint32_t page)> & visible,
            const std::function<bool(uint32_t page)> & used);

    // the graph of the last prepare() failed or was never computed, and the backend is idle: release what the copy and
    // split threads wait for
    void cancel();

    // pool row of a cell whose page is resident
    int64_t row(uint32_t cell) const;

    // the current ubatch attends pages that stream (its attention waits for the copy engine)
    bool synced() const { return n_streamed > 0; }

    // page selection: the attention of the current ubatch measures the pages, and may skip some
    bool selects() const { return sel_active; }

    // the kv-stream input (ggml_flash_attn_ext_set_kv_stream): I32 [max(n_pages, 3), 1 + n_layer]; row 0 the step tags
    // (the copy tag, the split tag, the selection tag), row 1 + ikv layer ikv's page table: n_pages = n_kv/page_size - split_pages()
    // entries from the first page after the CPU's, slots of resident pages, -1 - ring index of streamed ones,
    // a written page's slot for pages that are masked for the whole ubatch,
    // GGML_FA_PAGE_SKIP for those the layer does not attend
    void set_input(ggml_tensor * dst, uint32_t n_kv) const;

    // layer ikv's host-visible addresses for ggml_flash_attn_ext_set_kv_stream (its sync flags, the page runs, its split
    // hand-over)
    const ggml_fa_kv_stream * fa_kv_stream(int32_t ikv) const;

    // runs of the resident attended pages, for gathers built into a graph
    std::vector<run> runs(uint32_t n_kv) const;

    // split attention: the first pages the CPU attends in the current ubatch (0: no split), and layer ikv's hand-over
    uint32_t split_pages() const { return n_split; }
    ggml_fa_split * split(int32_t ikv) const { return &split_desc[ikv]; }

    // waves: does the stream use them, how many each layer of the current ubatch has (0: nothing streams, or no waves),
    // and the ring they share
    bool     has_waves()  const { return wave_pages > 0 && ring_packed(); }
    uint32_t n_waves()    const { return has_waves() ? (n_streamed + wave_pages - 1)/wave_pages : 0; }
    uint32_t ring_slots() const { return wave_slots; }
    size_t   ring_size()  const { return (size_t) wave_pages*wave_slots*ring_page_size()/2; }

    // device slot of layer ikv: [n_embd_gqa, kv_size]; with waves the ring, for every layer
    ggml_tensor * slot_k(int32_t ikv) const { return slots[ikv % 2].k; }
    ggml_tensor * slot_v(int32_t ikv) const { return slots[ikv % 2].v; }

    // the slot as one byte tensor, its K rows from byte 0 and its V rows from byte slot_v_offs() (the ring of
    // ggml_flash_attn_ext_set_kv_stream)
    ggml_tensor * slot_raw(int32_t ikv) const { return slots[ikv % 2].raw; }
    int64_t       slot_v_offs() const { return ring_v_offs; }

    // sync flags of layer ikv
    const uint32_t * ready   (int32_t ikv) const { return flags + ikv; }
    uint32_t       * consumed(int32_t ikv) const { return flags + layers.size() + ikv; }

    // changes whenever a page moves, so graphs built around the layout (gathers) are not reused across moves
    uint64_t layout() const { return layout_id; }

    // forget every page (the cache was cleared)
    void clear();

    // pool pages
    uint32_t n_pool() const { return n_slots; }
    size_t   slots_size() const { return slots_buf ? ggml_backend_buffer_get_size(slots_buf.get()) : 0; }

    // pages each device slot holds
    uint32_t n_ring() const { return slots[0].k ? (uint32_t) (slots[0].k->ne[1]/page_size) : 0; }

    // the slots hold the streamed pages packed (paged prefill and decode), so they can be smaller than the context
    bool ring_packed() const { return prefill_paged && !debug_rotate; }

    // bytes of one page in both slots
    size_t ring_page_size() const { return 2*page_size*(row_size(0, false) + row_size(0, true)); }

    // resizing the pool (the cache reallocates the pool tensors in between): release_pool writes every resident page
    // back to the host store if it was written since it was loaded, frees the slots, and leaves the pool empty and the
    // backend idle; set_pool then takes the new pool size and allocates slots of n_ring pages (0: every page that is
    // not resident), and the pages come back on demand
    void release_pool();
    void set_pool(uint32_t n_slots, uint32_t n_ring = 0);

    // after release_pool, when the new pool could not be allocated: no pool, every page in the host store; nothing may
    // reserve or run graphs on the cache until set_pool
    void drop_pool();
    bool has_pool() const { return n_slots > 0; }

    // the memory the stream holds beside the cache's own tensors (the pool): the host store and the two device slots.
    // Also when the stream was made with no_alloc (memory fitting), from the sizes it would allocate; the slots then
    // count as a whole layer each, the most they take before set_backend
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // rows [c0, c1) of layer ikv, wherever they live; for state save/restore, with the backend idle
    void get_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, void * dst);
    void set_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, const void * src);

private:
    void   alloc_slots(int64_t rows, bool no_alloc);
    int    n_alloc_slots() const { return slots[1].raw == slots[0].raw ? 1 : 2; }
    // the number of layer ikv's first wave in the current ubatch, and the ring page of its i-th streamed page
    uint32_t wave_of  (int32_t ikv) const { return wave_first + ikv*n_waves(); }
    uint32_t ring_page(int32_t ikv, uint32_t i) const {
        return has_waves() ? (wave_of(ikv) + i/wave_pages) % wave_slots*wave_pages + i % wave_pages : i;
    }
    size_t row_size(int32_t ikv, bool is_v) const;
    char * host(int32_t ikv, bool is_v, uint32_t page) const;

    void assign(uint32_t page, uint32_t slot);
    void evict(uint32_t page);
    void zero_host(uint32_t page);

    // runs of host pages (page) to pages of the device slot (slot): one list for every layer, or one per layer
    typedef std::vector<std::vector<run>> layer_runs;
    static const std::vector<run> & runs_of(const layer_runs & l, int32_t ikv) { return l.size() == 1 ? l[0] : l[ikv]; }

    // copies of one ubatch
    struct job {
        uint32_t tag;
        std::shared_ptr<const layer_runs> copies;
        ggml_backend_event_t wb = nullptr; // write-backs the copies read, recorded on the compute stream
        bool ahead = false;                // the next ubatch probably streams the same: prefetch it
        uint64_t ubatch = 0;               // n_prepared when it was queued
        uint32_t n_waves = 0;              // per layer, 0 without waves
        uint32_t first   = 0;              // number of the first one
    };

    // copier: the layers copied ahead for the next job
    struct prefetch {
        bool             valid  = false;
        uint64_t         ubatch = 0; // the ubatch it was copied for: the one after its job's
        uint64_t         epoch  = 0;
        uint64_t         g_end  = 0; // copy events up to the prefetched layers
        std::shared_ptr<const layer_runs> copies;
        uint32_t         n_waves = 0;
    };
    static constexpr int32_t n_prefetch = 2; // one layer per device slot (with waves, one wave per slot of the ring)

    void copier_main();
    void publisher_main();
    void splitter_main();
    void split_layer(int32_t ikv, uint32_t n_rows, uint32_t n_tok);
    void drain();

    // spin until cond() holds; false if stopping. A wait longer than the timeout is a bug: log the queue state and abort
    template <typename F>
    bool wait_for(F cond, const char * what, int32_t ikv, uint32_t wait_tag);
    void log_state() const;

    const std::vector<layer> layers;
    uint32_t       n_slots;
    const uint32_t kv_size;
    const uint32_t n_pages;

    ggml_backend_dev_t dev;
    ggml_backend_t     backend = nullptr;

    // host store: per layer, K pages then V pages, in page order
    ggml_backend_buffer_ptr host_buf;
    size_t                  host_size = 0; // bytes of the host store, also with no_alloc
    std::vector<size_t>     host_offs; // [n_layer] start of the layer's K pages

    ggml_context_ptr        slots_ctx;
    ggml_backend_buffer_ptr slots_buf;
    struct slot {
        ggml_tensor * raw = nullptr;
        ggml_tensor * k   = nullptr;
        ggml_tensor * v   = nullptr;
    };
    slot                    slots[2] = {};
    int64_t                 ring_v_offs = 0;

    std::vector<int32_t> page_slot; // [n_pages] pool slot, -1 if not resident
    std::vector<int32_t> slot_page; // [n_slots] page, -1 if free
    std::vector<int32_t> page_ring; // [n_pages] ring index of a streamed page in the current ubatch, -1 otherwise
    std::vector<uint8_t> page_idle; // [n_pages] attended, but masked for the whole ubatch, and not resident
    int32_t              idle_slot = -1; // what the page table holds for them: the slot of a page the ubatch writes
    static constexpr uint32_t max_swaps = 4; // resident pages replaced per ubatch because they became idle
    std::vector<uint8_t> dirty;     // resident page written since it was loaded
    std::vector<uint8_t> saved;     // the host store holds the page

    std::vector<ggml_fa_page_run> run_list;
    ggml_fa_page_runs             runs_desc = {};

    uint64_t layout_id  = 0;
    uint32_t n_streamed = 0; // pages streamed in the current ubatch
    uint32_t tag        = 0; // tag of the current ubatch, counts the ubatches that streamed
    uint64_t n_prepared = 0; // counts every ubatch, streamed or not: a prefetch only serves the ubatch right after its job

    // write-backs since the last job, for the next one to wait for
    ggml_backend_event_t wb_pending = nullptr;

    // copy engine
    const ggml_backend_copy_engine_i * ce_iface = nullptr;
    ggml_backend_copy_engine_t         ce       = nullptr;
    uint32_t *                         flags    = nullptr; // ready[n_layer], consumed[n_layer], then the waves' flags
    uint32_t *                         wave_flags = nullptr; // ready[wave_slots], consumed[wave_slots]

    // waves
    uint32_t wave_pages = 0; // LLAMA_KV_STREAM_WAVE: pages per slot of the ring, 0: off
    uint32_t wave_slots = 4;
    uint32_t wave_next  = 0; // the next wave's number (wraps; compared by difference)
    uint32_t wave_first = 0; // the first one of the current ubatch
    std::vector<std::vector<ggml_fa_page_run>> wave_run_list; // [n_layer], prefill: run_list with the layer's ring pages
    std::vector<ggml_fa_page_runs>             wave_runs;     // [n_layer]

    static constexpr int n_events = 64;

    std::thread             copier;
    std::thread             publisher;
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<job>         jobs;            // queued by prepare, taken by the copier
    // a prefetch is published by the copier
    struct span { int32_t ikv; uint32_t tag; bool prefetch = false; uint32_t * flag = nullptr; };
    span                    spans[n_events]; // by event: the layer copy it marks
    std::atomic<uint64_t>   n_enqueued{0};   // layer copies queued on the copy engine
    std::atomic<uint64_t>   n_published{0};  // layer copies published
    uint64_t                n_jobs = 0;      // jobs queued (main thread)
    std::atomic<uint64_t>   n_jobs_done{0};  // jobs fully queued on the copy engine
    std::atomic<bool>       stop{false};
    std::atomic<uint64_t>   epoch{0};        // bumped by drain: the host store or the slots may change, prefetches are stale

    bool     prefill_paged = false;

    // split attention
    struct split_job {
        uint32_t tag;
        uint32_t n_rows; // K/V rows the CPU attends: the first n_split pages
        uint32_t n_tok;  // query tokens
    };
    float                              split_frac    = 0.0f; // LLAMA_KV_SPLIT: the share in use
    int                                split_threads = 8;    // LLAMA_KV_SPLIT_THREADS

    // LLAMA_KV_SPLIT=auto: hill climbing on the time per token written, in windows of split_window decode ubatches
    struct split_tuner {
        bool                 on       = false;
        int                  phase    = 0;     // 0: measure the base share, 1: measure a probe, 2: settled
        float                base     = 0.0f;  // the share kept so far
        float                probe    = 0.0f;
        float                dir      = 1.0f;
        bool                 turned   = false; // the other direction was tried
        bool                 leaped   = false; // from no split, the step after a first step that did not pay was tried
        double               t_base   = 0.0;   // us per token at the base share
        int                  skip     = 0;     // ubatches not counted after a change (graph rebuild)
        uint32_t             settled  = 0;     // ubatches since settling
        uint32_t             n_out    = 0;     // streamed pages when settled
        std::vector<std::pair<int64_t, uint32_t>> samples; // (us, tokens) of a ubatch
        int64_t              t_last   = 0;     // time of the last decode prepare
        uint64_t             n_last   = 0;     // its n_prepared
        uint32_t             c_last   = 0;     // its first cell
    } tuner;
    static constexpr int   split_window = 16;
    static constexpr float split_step   = 0.1f; // 0.05 got stuck at 0: a small share does not cover the split's fixed cost
    float split_tune(uint32_t n_out, bool decode, uint32_t cell0);
    int64_t                            split_n_head  = 0;    // query heads
    uint32_t                           n_split       = 0;    // pages the CPU attends in the current ubatch
    uint32_t                           split_tag     = 0;    // counts the ubatches that split
    mutable std::vector<ggml_fa_split> split_desc;           // [n_layer]
    mutable std::vector<ggml_fa_kv_stream> fa_desc;          // [n_layer], ggml_flash_attn_ext_set_kv_stream
    float *                            split_q       = nullptr; // shared buffers, per layer
    float *                            split_out     = nullptr;
    float *                            split_lse     = nullptr;
    uint32_t *                         split_flags   = nullptr; // q_ready[n_layer], out_ready[n_layer]
    std::thread                        splitter;
    std::condition_variable            split_cv;
    std::deque<split_job>              split_jobs;
    ggml_threadpool *                  split_pool    = nullptr;
    std::vector<uint8_t>               split_work;

    // page selection
    void sel_reset();                             // the next ubatch that can measure reads every page
    void sel_harvest();                           // take over the weights of the last full read, if it has finished
    bool sel_step(uint32_t n_tokens, uint32_t cell0, uint32_t n_out); // true: stream only the chosen pages
    void sel_choose(uint32_t n_att);
    uint32_t              sel_pages   = 0;        // LLAMA_KV_STREAM_SELECT, 0: off
    uint32_t              sel_every   = 16;       // LLAMA_KV_STREAM_SELECT_EVERY
    float *               sel_shared  = nullptr;  // [n_layer][n_pages], written by the attention
    uint32_t *            sel_ready   = nullptr;  // [n_layer]
    bool                  sel_active  = false;    // the current ubatch measures
    bool                  sel_partial = false;    // the current ubatch skips pages
    bool                  sel_valid   = false;    // sel_weights may be used
    uint32_t              sel_tag     = 0;        // counts the ubatches that measure
    uint32_t              sel_pending = 0;        // tag of a full read whose weights were not taken yet, 0: none
    uint32_t              sel_left    = 0;        // ubatches until the next full read
    uint32_t              sel_cell0   = 0;        // first cell of the last ubatch
    std::vector<float>    sel_weights;            // [n_layer][n_pages] of the last full read
    std::vector<int32_t>  sel_ring;               // [n_layer][n_pages] ring index of a chosen page, -1 otherwise
    std::shared_ptr<const layer_runs> sel_copies; // the chosen pages, null: to be chosen
    uint64_t              sel_layout  = 0;        // what they were chosen for
    uint32_t              sel_n_att   = 0;
    std::vector<uint8_t>  sel_idle;
    std::vector<uint8_t>  sel_known;              // [n_pages] the last full read attended the page
    uint64_t              sel_n_full  = 0;        // statistics: full reads, skipping ubatches
    uint64_t              sel_n_part  = 0;
    uint64_t              sel_n_held  = 0;        // share of a full read's attention on the pages used before it
    double                sel_held    = 0.0;
    double                sel_held_min = 1.0;     // of one layer

    bool     debug_rotate = false;

    int64_t  timeout_us = 30*1000*1000; // LLAMA_KV_STREAM_TIMEOUT, seconds
    uint32_t rotation     = 0;
};

// The driver can hand freed device memory back some milliseconds after the free returns (amdgpu, RX 9070: about 20 ms
// per GiB). An allocation made before that takes new memory while the old is still held, so for a moment the device
// holds both. Usage: read the free memory
// (llama_kv_stream_dev_free) before the free, then wait until n_freed more bytes are reported, at most
// LLAMA_KV_STREAM_FREE_WAIT ms (default 200, 0: do not wait).
size_t llama_kv_stream_dev_free(ggml_backend_dev_t dev);
void   llama_kv_stream_wait_freed(ggml_backend_dev_t dev, size_t free_before, size_t n_freed);
