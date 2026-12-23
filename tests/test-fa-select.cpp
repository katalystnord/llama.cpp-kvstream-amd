// Page selection of kv-stream's decode attention (ggml_flash_attn_ext_set_kv_stream, SELECT) on a GPU backend that has it:
//   1. with pages in the pool, in the ring and skipped, the output is that of the CPU's attention over contiguous K/V with
//      the skipped pages masked;
//   2. the reported weight of each page is its share of the softmax, summed over the query rows, in double precision;
//      skipped pages report -1;
//   3. without skipped pages the output is the one of the same attention without SELECT.
// FA_SELECT_CPU_ONLY=1, or no such backend: nothing to test.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-copy-engine.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

static constexpr int64_t D    = 256;
static constexpr int64_t PAGE = 256;

struct sel_case {
    ggml_type type_k;
    ggml_type type_v;
    int64_t   n_head_kv;
    int64_t   gqa;
    int64_t   nb;
    int64_t   n_pages;
    bool      skip;
};

static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & x) {
    std::vector<uint8_t> out(ggml_row_size(type, x.size()));
    ggml_quantize_chunk(type, x.data(), out.data(), 0, x.size()/D, D, nullptr);
    return out;
}

static double diff(const std::vector<float> & a, const std::vector<float> & b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - b[i]);
        d = e <= d ? d : e; // keeps a NaN
    }
    return d;
}

static bool check(const sel_case & c, ggml_backend_t gpu, float * weights, uint32_t * ready) {
    std::mt19937 rng(17*c.nb + c.gqa + 100*c.type_k + c.n_pages);
    std::normal_distribution<float> normal;

    const int64_t n_head = c.n_head_kv*c.gqa;
    const int64_t n_kv   = c.n_pages*PAGE;
    const float   scale  = 1.0f/16;

    // K/V rows [n_kv][n_head_kv][D], q [n_head][nb][D]
    std::vector<float> k(n_kv*c.n_head_kv*D), v(k.size()), q(n_head*c.nb*D);
    for (auto * x : { &k, &v, &q }) {
        for (auto & e : *x) {
            e = normal(rng);
        }
    }
    const auto kq = quantize(c.type_k, k);
    const auto vq = quantize(c.type_v, v);

    // a third of the pages each in the pool and the ring, the others skipped or in the ring too
    std::vector<int32_t> table(c.n_pages);
    int32_t n_pool = 0, n_ring = 0;
    for (int64_t p = 0; p < c.n_pages; ++p) {
        const int what = p == 0 ? 2 : p + 1 == c.n_pages ? 0 : rng() % 3; // the first page skipped, the last one written
        table[p] = what == 0 ? n_pool++ : what == 1 || !c.skip ? -1 - n_ring++ : GGML_FA_PAGE_SKIP;
    }

    // the last cells are empty, and the query tokens do not see the ones after them
    std::vector<ggml_fp16_t> mask(c.nb*n_kv), mask_ref;
    for (int64_t i = 0; i < c.nb; ++i) {
        for (int64_t t = 0; t < n_kv; ++t) {
            mask[i*n_kv + t] = ggml_fp32_to_fp16(t < n_kv - 100 + i ? 0.0f : -INFINITY);
        }
    }
    mask_ref = mask;
    for (int64_t i = 0; i < c.nb; ++i) {
        for (int64_t t = 0; t < n_kv; ++t) {
            if (table[t/PAGE] == GGML_FA_PAGE_SKIP) {
                mask_ref[i*n_kv + t] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
    }

    // attention on a backend; paged: over the table, with SELECT or not
    const auto run = [&](ggml_backend_t be, bool paged, bool select, std::vector<float> & out) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        std::unique_ptr<ggml_context, void (*)(ggml_context *)> ctx(ggml_init(ip), ggml_free);
        const int64_t rows = paged ? std::max(n_pool, 1)*PAGE : n_kv;

        const auto heads = [&](ggml_tensor * t) {
            return ggml_view_4d(ctx.get(), t, D, t->ne[1], c.n_head_kv, 1, t->nb[1], ggml_row_size(t->type, D), ggml_nbytes(t), 0);
        };
        ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, D, c.nb, n_head, 1);
        ggml_tensor * tk = ggml_new_tensor_2d(ctx.get(), c.type_k, D*c.n_head_kv, rows);
        ggml_tensor * tv = ggml_new_tensor_2d(ctx.get(), c.type_v, D*c.n_head_kv, rows);
        ggml_tensor * tm = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, c.nb, 1, 1);
        const int64_t nc = std::max<int64_t>(c.n_pages, 3);
        ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, nc, 2);
        const size_t v_offs = GGML_PAD((size_t) std::max(n_ring, 1)*PAGE*tk->nb[1], 256);
        ggml_tensor * ring  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, v_offs + (size_t) std::max(n_ring, 1)*PAGE*tv->nb[1]);
        ggml_tensor * fa    = ggml_flash_attn_ext(ctx.get(), tq, heads(tk), heads(tv), tm, scale, 0.0f, 0.0f);

        ggml_fa_kv_stream kvs = {};
        kvs.weights       = weights;
        kvs.weights_ready = ready;
        if (paged) {
            ggml_flash_attn_ext_set_kv_stream(fa, input, ring, v_offs, 1, c.n_pages, PAGE, &kvs,
                    GGML_FA_KV_STREAM_PAGES | (select ? GGML_FA_KV_STREAM_SELECT : 0));
        }
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        if (!ggml_backend_supports_op(be, fa)) {
            return false;
        }
        std::unique_ptr<ggml_backend_buffer, void (*)(ggml_backend_buffer_t)> buf(
                ggml_backend_alloc_ctx_tensors(ctx.get(), be), ggml_backend_buffer_free);

        ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
        const auto & m = paged ? mask : mask_ref;
        ggml_backend_tensor_set(tm, m.data(), 0, ggml_nbytes(tm));
        if (paged) {
            std::vector<int32_t> in(2*nc, 0);
            in[2] = 7;
            std::copy(table.begin(), table.end(), in.begin() + nc);
            ggml_backend_tensor_set(input, in.data(), 0, ggml_nbytes(input));
            const size_t pk = PAGE*tk->nb[1], pv = PAGE*tv->nb[1];
            for (int64_t p = 0; p < c.n_pages; ++p) {
                if (table[p] >= 0) {
                    ggml_backend_tensor_set(tk, kq.data() + p*pk, table[p]*pk, pk);
                    ggml_backend_tensor_set(tv, vq.data() + p*pv, table[p]*pv, pv);
                } else if (table[p] != GGML_FA_PAGE_SKIP) {
                    ggml_backend_tensor_set(ring, kq.data() + p*pk, (-1 - table[p])*pk, pk);
                    ggml_backend_tensor_set(ring, vq.data() + p*pv, v_offs + (-1 - table[p])*pv, pv);
                }
            }
        } else {
            ggml_backend_tensor_set(tk, kq.data(), 0, ggml_nbytes(tk));
            ggml_backend_tensor_set(tv, vq.data(), 0, ggml_nbytes(tv));
        }

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, fa);
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        out.resize(ggml_nelements(fa));
        ggml_backend_tensor_get(fa, out.data(), 0, ggml_nbytes(fa));
        return true;
    };

    std::vector<float> out_ref, out_sel, out_all;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const bool ok_cpu = run(cpu, false, false, out_ref);
    ggml_backend_free(cpu);

    *ready = 0;
    std::fill(weights, weights + c.n_pages, NAN);
    const bool ok_gpu = run(gpu, true, true, out_sel);
    const bool ok_all = c.skip || run(gpu, true, false, out_all);
    const bool signaled = *ready == 7;

    // the page weights in double precision, from the K the kernel reads
    std::vector<float> kd(k.size());
    ggml_get_type_traits(c.type_k)->to_float(kq.data(), kd.data(), kd.size());
    std::vector<double> want(c.n_pages, 0.0);
    std::vector<double> s(n_kv);
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t i = 0; i < c.nb; ++i) {
            double mx = -INFINITY;
            for (int64_t t = 0; t < n_kv; ++t) {
                double dot = 0.0;
                for (int64_t d = 0; d < D; ++d) {
                    dot += (double) q[(h*c.nb + i)*D + d]*kd[(t*c.n_head_kv + h/c.gqa)*D + d];
                }
                s[t] = dot*scale + ggml_fp16_to_fp32(mask_ref[i*n_kv + t]);
                mx   = std::fmax(mx, s[t]);
            }
            double sum = 0.0;
            for (auto & x : s) {
                x = std::exp(x - mx);
                sum += x;
            }
            for (int64_t t = 0; t < n_kv; ++t) {
                want[t/PAGE] += s[t]/sum;
            }
        }
    }
    double d_w = 0.0;
    for (int64_t p = 0; p < c.n_pages; ++p) {
        const double w = table[p] == GGML_FA_PAGE_SKIP ? -1.0 : want[p];
        const double e = std::fabs(weights[p] - w)/std::fmax(1.0, w);
        d_w = e <= d_w ? d_w : e;
    }

    const bool ran   = ok_cpu && ok_gpu && ok_all && out_sel.size() == out_ref.size();
    const double d_o = ran ? diff(out_sel, out_ref) : NAN;
    const double d_a = ran && !c.skip ? diff(out_sel, out_all) : 0.0;
    const bool ok    = ran && signaled && d_o <= 1e-2 && d_w <= 1e-2 && d_a <= 1e-6;
    printf("%-5s K %-5s V, GQA %lld, %lld tokens, %3lld pages (%d pool, %d ring): %s  (|out - cpu| %.1e, weights %.1e, "
            "|out - without SELECT| %.1e%s%s)\n", ggml_type_name(c.type_k), ggml_type_name(c.type_v), (long long) c.gqa,
            (long long) c.nb, (long long) c.n_pages, n_pool, n_ring, ok ? "ok" : "FAIL", d_o, d_w, d_a,
            ran ? "" : ", not taken", signaled ? "" : ", no signal");
    return ok;
}

int main() {
    const char * cpu_only = getenv("FA_SELECT_CPU_ONLY");
    if (cpu_only && atoi(cpu_only)) {
        printf("skipped\n");
        return 0;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_copy_engine_get_iface_t get = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !get; ++i) {
        dev = ggml_backend_dev_get(i);
        get = (ggml_backend_copy_engine_get_iface_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_copy_engine");
    }
    const ggml_backend_copy_engine_i * iface = get ? get() : nullptr;
    if (!iface) {
        printf("no backend with a copy engine, skipped\n");
        return 0;
    }
    ggml_backend_t             gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_copy_engine_t ce  = iface->init(dev, 4);
    float    * weights = (float *)    iface->alloc_shared(ce, 1024*sizeof(float));
    uint32_t * ready   = (uint32_t *) iface->alloc_shared(ce, sizeof(uint32_t));

    int bad = 0;
    const ggml_type types[3][2] = { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }, { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 } };
    for (const auto & t : types) {
        for (int64_t gqa : { 6, 8 }) {
            for (int64_t nb : { 1, 2, 3, 4, 5, 8 }) {
                for (bool skip : { true, false }) {
                    // 24 query heads (GQA 6) or 16 (GQA 8); sizes from less than one block per split to many
                    bad += !check({ t[0], t[1], gqa == 6 ? 4 : 2, gqa, nb, nb % 2 ? 37 : 12, skip }, gpu, weights, ready);
                }
            }
        }
    }
    iface->free(ce);
    ggml_backend_free(gpu);
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
