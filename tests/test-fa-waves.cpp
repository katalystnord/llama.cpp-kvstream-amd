// Waves of kv-stream's paged attention (ggml_flash_attn_ext_set_kv_stream, WAVES): a ring smaller than the pages that
// stream, refilled while the op runs. A thread stands in for the copy thread of llama-kv-stream.cpp: it fills a slot once
// the op released it and then raises the slot's flag. Two ops in a row share the ring, as two layers do. Each output has
// to be that of the CPU's attention over contiguous K/V, on
//   - the CPU backend, and
//   - the first backend with a copy engine that takes paged K/V, unless FA_WAVES_CPU_ONLY=1.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-copy-engine.h"
#include "ggml-cpu.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

static constexpr int64_t D    = 256;
static constexpr int64_t PAGE = 256;
static constexpr int     N_OPS = 2;
static constexpr size_t  PINNED = 64u << 20;

struct wave_case {
    ggml_type type_k;
    ggml_type type_v;
    int64_t   gqa;
    int64_t   nb;
    int64_t   n_pages;
    int32_t   wave_pages;
    int32_t   slots;
    uint32_t  first; // number of the first wave
};

static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & x) {
    std::vector<uint8_t> out(ggml_row_size(type, x.size()));
    ggml_quantize_chunk(type, x.data(), out.data(), 0, x.size()/D, D, nullptr);
    return out;
}

static std::atomic<uint32_t> & flag(uint32_t * p) { return *reinterpret_cast<std::atomic<uint32_t> *>(p); }

// flags: ready[slots], consumed[slots]
// pinned: host memory the copy engine may read (PINNED bytes), for the pages that stream; nullptr without a copy engine
static bool check(const wave_case & c, ggml_backend_t be, const ggml_backend_copy_engine_i * iface, ggml_backend_copy_engine_t ce,
        uint32_t * flags, char * pinned) {
    std::mt19937 rng(c.nb + 1000*c.n_pages + c.type_k);
    std::normal_distribution<float> normal;

    const int64_t n_head_kv = c.gqa == 6 ? 4 : 2;
    const int64_t n_head    = n_head_kv*c.gqa;
    const int64_t n_kv      = c.n_pages*PAGE;
    const float   scale     = 1.0f/16;
    const bool    prefill   = c.nb > 96; // more query tokens take page runs, as in llama_kv_stream

    std::vector<uint8_t>     kq[N_OPS], vq[N_OPS];
    std::vector<float>       q(n_head*c.nb*D);
    for (int o = 0; o < N_OPS; ++o) {
        std::vector<float> k(n_kv*n_head_kv*D), v(k.size());
        for (auto * x : { &k, &v }) {
            for (auto & e : *x) {
                e = normal(rng);
            }
        }
        kq[o] = quantize(c.type_k, k);
        vq[o] = quantize(c.type_v, v);
    }
    for (auto & e : q) {
        e = normal(rng);
    }
    const char * k_src[N_OPS], * v_src[N_OPS];
    size_t used = 0;
    const auto source = [&](const std::vector<uint8_t> & x) {
        if (!pinned) {
            return (const char *) x.data();
        }
        GGML_ASSERT(used + x.size() <= PINNED);
        memcpy(pinned + used, x.data(), x.size());
        used += GGML_PAD(x.size(), 256);
        return (const char *) pinned + used - GGML_PAD(x.size(), 256);
    };
    for (int o = 0; o < N_OPS; ++o) {
        k_src[o] = source(kq[o]);
        v_src[o] = source(vq[o]);
    }
    std::vector<ggml_fp16_t> mask(c.nb*n_kv);
    for (int64_t i = 0; i < c.nb; ++i) {
        for (int64_t t = 0; t < n_kv; ++t) {
            mask[i*n_kv + t] = ggml_fp32_to_fp16(t < n_kv - c.nb + i ? 0.0f : -INFINITY);
        }
    }

    // the last page and about a fourth of the others are resident, the rest streams
    std::vector<int32_t> slot(c.n_pages);
    std::vector<int64_t> out_pages;
    int32_t n_pool = 0;
    for (int64_t p = 0; p < c.n_pages; ++p) {
        if (p + 1 == c.n_pages || (p > 0 && rng() % 4 == 0)) {
            slot[p] = n_pool++;
        } else {
            slot[p] = -1;
            out_pages.push_back(p);
        }
    }
    const int32_t n_waves = ((int32_t) out_pages.size() + c.wave_pages - 1)/c.wave_pages;
    const int32_t n_ring  = c.wave_pages*c.slots;

    // one spare wave at the end: an empty range
    const int32_t n_ranges = n_waves + 1;
    const int64_t nc = c.n_pages + 1 + n_ranges;
    std::vector<int32_t> in((1 + N_OPS)*nc, 0);
    std::vector<ggml_fa_page_run> run_list[N_OPS];
    ggml_fa_page_runs             runs[N_OPS];
    for (int o = 0; o < N_OPS; ++o) {
        int32_t * table = in.data() + (1 + o)*nc;
        int32_t * w     = table + c.n_pages;
        const uint32_t first = c.first + o*n_waves; // the empty range does not count
        w[0] = (int32_t) first;
        int32_t i = 0;
        for (int64_t p = 0; p < c.n_pages; ++p) {
            table[p] = slot[p];
            int32_t wave = 0;
            if (slot[p] < 0) {
                wave = i/c.wave_pages;
                if (i > 0 && i % c.wave_pages == 0) {
                    w[wave] = (int32_t) p; // the range before ends here
                }
                table[p] = -1 - (int32_t) ((first + wave) % c.slots*c.wave_pages + i % c.wave_pages);
                i++;
            }
            const int32_t pool = slot[p] >= 0, pos = pool ? table[p] : -1 - table[p];
            auto & l = run_list[o];
            if (!l.empty() && l.back().pool == pool && l.back().pos + l.back().n == pos && (pool || l.back().wave == wave)) {
                l.back().n++;
            } else {
                l.push_back({ (int32_t) p, pos, 1, pool, wave });
            }
        }
        w[n_waves] = w[n_waves + 1] = (int32_t) c.n_pages;
        runs[o] = { (int32_t) run_list[o].size(), run_list[o].data() };
    }

    const auto attend = [&](ggml_backend_t b, bool paged, std::vector<float> * out) {
        ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        std::unique_ptr<ggml_context, void (*)(ggml_context *)> ctx(ggml_init(ip), ggml_free);
        const int64_t rows = paged ? n_pool*PAGE : n_kv;

        const auto heads = [&](ggml_tensor * t) {
            return ggml_view_4d(ctx.get(), t, D, t->ne[1], n_head_kv, 1, t->nb[1], ggml_row_size(t->type, D), ggml_nbytes(t), 0);
        };
        ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, D, c.nb, n_head, 1);
        ggml_tensor * tm = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, c.nb, 1, 1);
        ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, nc, 1 + N_OPS);
        const size_t row_k  = ggml_row_size(c.type_k, D*n_head_kv), row_v = ggml_row_size(c.type_v, D*n_head_kv);
        const size_t v_offs = GGML_PAD(n_ring*PAGE*row_k, 256);
        ggml_tensor * ring  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, v_offs + n_ring*PAGE*row_v);

        ggml_fa_kv_stream kvs[N_OPS] = {};
        ggml_tensor * tk[N_OPS], * tv[N_OPS], * fa[N_OPS];
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        for (int o = 0; o < N_OPS; ++o) {
            tk[o] = ggml_new_tensor_2d(ctx.get(), c.type_k, D*n_head_kv, rows);
            tv[o] = ggml_new_tensor_2d(ctx.get(), c.type_v, D*n_head_kv, rows);
            fa[o] = ggml_flash_attn_ext(ctx.get(), tq, heads(tk[o]), heads(tv[o]), tm, scale, 0.0f, 0.0f);
            if (paged) {
                kvs[o].ready      = flags;
                kvs[o].consumed   = flags + c.slots;
                kvs[o].runs       = &runs[o];
                kvs[o].n_waves    = n_ranges;
                kvs[o].wave_slots = c.slots;
                ggml_flash_attn_ext_set_kv_stream(fa[o], input, ring, v_offs, 1 + o, c.n_pages, PAGE, &kvs[o],
                        GGML_FA_KV_STREAM_PAGES | GGML_FA_KV_STREAM_SYNC | GGML_FA_KV_STREAM_WAVES |
                        (prefill ? GGML_FA_KV_STREAM_RUNS : 0));
            }
            ggml_prec_set_acc(fa[o], GGML_PREC_F32);
            if (!ggml_backend_supports_op(b, fa[o])) {
                return false;
            }
            ggml_build_forward_expand(gf, fa[o]);
        }
        std::unique_ptr<ggml_backend_buffer, void (*)(ggml_backend_buffer_t)> buf(
                ggml_backend_alloc_ctx_tensors(ctx.get(), b), ggml_backend_buffer_free);

        ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
        ggml_backend_tensor_set(tm, mask.data(), 0, ggml_nbytes(tm));
        ggml_backend_tensor_set(input, in.data(), 0, ggml_nbytes(input));
        const size_t pk = PAGE*row_k, pv = PAGE*row_v;
        for (int o = 0; o < N_OPS; ++o) {
            if (!paged) {
                ggml_backend_tensor_set(tk[o], kq[o].data(), 0, ggml_nbytes(tk[o]));
                ggml_backend_tensor_set(tv[o], vq[o].data(), 0, ggml_nbytes(tv[o]));
                continue;
            }
            for (int64_t p = 0; p < c.n_pages; ++p) {
                if (slot[p] >= 0) {
                    ggml_backend_tensor_set(tk[o], kq[o].data() + p*pk, slot[p]*pk, pk);
                    ggml_backend_tensor_set(tv[o], vq[o].data() + p*pv, slot[p]*pv, pv);
                }
            }
        }

        // the copy thread
        std::atomic<bool> give_up { false };
        std::thread copier;
        if (paged) {
            for (int32_t s = 0; s < c.slots; ++s) {
                flag(flags + s) = flag(flags + c.slots + s) = c.first; // as if every earlier wave was read
            }
            copier = std::thread([&]() {
                for (uint32_t u = 0; u < (uint32_t) (N_OPS*n_waves); ++u) {
                    const int o = u/n_waves, w = u % n_waves;
                    const uint32_t number = c.first + u, s = number % c.slots;
                    while ((int32_t) (flag(flags + c.slots + s) - (number + 1 - c.slots)) < 0) {
                        if (give_up) {
                            return;
                        }
                        std::this_thread::yield();
                    }
                    for (int32_t i = 0; i < c.wave_pages && w*c.wave_pages + i < (int32_t) out_pages.size(); ++i) {
                        const int64_t p   = out_pages[w*c.wave_pages + i];
                        const int64_t pos = (int64_t) s*c.wave_pages + i;
                        char * r = (char *) ring->data;
                        if (ce) {
                            iface->copy_to_device(ce, r + pos*pk, k_src[o] + p*pk, pk);
                            iface->copy_to_device(ce, r + v_offs + pos*pv, v_src[o] + p*pv, pv);
                        } else {
                            memcpy(r + pos*pk, kq[o].data() + p*pk, pk);
                            memcpy(r + v_offs + pos*pv, vq[o].data() + p*pv, pv);
                        }
                    }
                    if (ce) {
                        iface->record(ce, 0);
                        while (!iface->done(ce, 0)) {
                            std::this_thread::yield();
                        }
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50)); // the op has to wait
                    }
                    flag(flags + s).store(number + 1, std::memory_order_release);
                }
            });
        }
        const bool ok = ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS;
        give_up = !ok;
        if (copier.joinable()) {
            copier.join();
        }
        for (int o = 0; ok && o < N_OPS; ++o) {
            out[o].resize(ggml_nelements(fa[o]));
            ggml_backend_tensor_get(fa[o], out[o].data(), 0, ggml_nbytes(fa[o]));
        }
        return ok;
    };

    std::vector<float> ref[N_OPS], out[N_OPS];
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 4);
    const bool ran = attend(cpu, false, ref) && attend(be, true, out);
    ggml_backend_free(cpu);

    double d = ran ? 0.0 : NAN;
    for (int o = 0; ran && o < N_OPS; ++o) {
        for (size_t i = 0; i < out[o].size(); ++i) {
            const double e = std::fabs((double) out[o][i] - ref[o][i]);
            d = e <= d ? d : e; // keeps a NaN
        }
    }
    // every slot released
    bool released = ran;
    for (int32_t u = 0; ran && u < std::min(c.slots, N_OPS*n_waves); ++u) {
        const uint32_t number = c.first + N_OPS*n_waves - 1 - u;
        released = released && flag(flags + c.slots + number % c.slots) == number + 1;
    }
    const bool ok = released && d <= 1e-2;
    printf("  %-5s K %-5s V, GQA %lld, %3lld tokens, %3lld pages (%zu stream), %d waves of %d, %d slots: %s  (|out - ref| %.1e%s)\n",
            ggml_type_name(c.type_k), ggml_type_name(c.type_v), (long long) c.gqa, (long long) c.nb, (long long) c.n_pages,
            out_pages.size(), n_waves, c.wave_pages, c.slots, ok ? "ok" : "FAIL", d, !ran ? ", not taken" : released ? "" : ", not released");
    return ok;
}

static int check_all(ggml_backend_t be, const ggml_backend_copy_engine_i * iface, ggml_backend_copy_engine_t ce, uint32_t * flags,
        char * pinned) {
    printf("%s:\n", ggml_backend_name(be));
    int bad = 0;
    const ggml_type types[3][2] = { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 } };
    for (const auto & t : types) {
        for (int64_t gqa : { 6, 8 }) {
            for (int64_t nb : { 1, 3, 5, 8, 17, 128 }) {
                if (gqa == 8 && nb > 96) {
                    continue; // no paged prefill for GQA 8
                }
                // many small waves, and a slot that holds everything; numbers that wrap
                bad += !check({ t[0], t[1], gqa, nb, 29, 2, 4, nb == 3 ? UINT32_MAX - 6 : 5 }, be, iface, ce, flags, pinned);
                bad += !check({ t[0], t[1], gqa, nb, 13, nb == 5 ? 16 : 5, 2, 0 }, be, iface, ce, flags, pinned);
            }
        }
    }
    return bad;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_cpu_set_n_threads(cpu, 4);
        std::vector<uint32_t> flags(64);
        bad += check_all(cpu, nullptr, nullptr, flags.data(), nullptr);
        ggml_backend_free(cpu);
    }

    const char * cpu_only = getenv("FA_WAVES_CPU_ONLY");
    if (!cpu_only || !atoi(cpu_only)) {
        ggml_backend_load_all();
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto get = (ggml_backend_copy_engine_get_iface_t) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(dev), "ggml_backend_copy_engine");
            if (const ggml_backend_copy_engine_i * iface = get ? get() : nullptr) {
                ggml_backend_t             gpu   = ggml_backend_dev_init(dev, nullptr);
                ggml_backend_copy_engine_t ce    = iface->init(dev, 4);
                uint32_t *                 flags = (uint32_t *) iface->alloc_shared(ce, 64*sizeof(uint32_t));
                bad += check_all(gpu, iface, ce, flags, (char *) iface->alloc_shared(ce, PINNED));
                iface->free(ce);
                ggml_backend_free(gpu);
                break;
            }
        }
    }
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
