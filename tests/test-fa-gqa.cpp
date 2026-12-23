// CPU flash attention with several query heads per KV head: the grouped-query decode path (a few query rows, 512 or more
// K/V rows) against the reference implementation, for every form the mask can take
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-ext.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static constexpr int64_t d = 64, n_head_kv = 2, n_kv = 640;

enum mask_form { MASK_PLAIN, MASK_ROWS, MASK_DERIVED };

static std::vector<float> run(mask_form form, ggml_type type_k, ggml_type type_v, int64_t n_tok, int64_t n_head, bool use_ref) {
    ggml_init_params params = { 32*1024*1024, nullptr, false };
    ggml_context_ptr ctx { ggml_init(params) };
    std::mt19937 rng(42);
    std::normal_distribution<float> dist;

    const auto random = [&](ggml_type type, int64_t rows, int64_t heads) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), type, d, rows, heads);
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) {
            x = dist(rng);
        }
        ggml_quantize_chunk(type, f.data(), t->data, 0, rows*heads, d, nullptr);
        return t;
    };
    ggml_tensor * q = random(GGML_TYPE_F32, n_tok, n_head);
    ggml_tensor * k = random(type_k, n_kv, n_head_kv);
    ggml_tensor * v = random(type_v, n_kv, n_head_kv);

    // token i sees every row up to n_kv - n_tok + i; kv_rows lists every third row
    const bool    derived = form == MASK_DERIVED; // no mask tensor: the rule is in the op's own inputs
    const int64_t n_cols = form == MASK_ROWS ? n_kv/3 : n_kv;
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_cols, n_tok);
    const ggml_fp16_t vis = ggml_fp32_to_fp16(0.0f), hid = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t i = 0; i < n_tok; ++i) {
        for (int64_t c = 0; c < n_cols; ++c) {
            const int64_t row = form == MASK_ROWS ? 3*c : c;
            ((ggml_fp16_t *) mask->data)[i*n_cols + c] = row <= n_kv - n_tok + i ? vis : hid;
        }
    }
    const float scale = 1.0f/std::sqrt((float) d);
    ggml_tensor * fa;
    if (form == MASK_ROWS) {
        ggml_tensor * rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_cols);
        for (int64_t i = 0; i < n_cols; ++i) {
            ((int32_t *) rows->data)[i] = (int32_t) (3*i);
        }
        fa = ggml_flash_attn_ext_rows(ctx.get(), q, k, v, mask, rows, scale, 0.0f, 0.0f);
    } else {
        fa = ggml_flash_attn_ext(ctx.get(), q, k, v, derived ? nullptr : mask, scale, 0.0f, 0.0f);
    }
    if (derived) {
        ggml_tensor * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_kv);
        ggml_tensor * lo  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_tok);
        ggml_tensor * hi  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_tok);
        for (int64_t c = 0; c < n_kv; ++c) {
            ((int32_t *) pos->data)[c] = (int32_t) c;
        }
        for (int64_t i = 0; i < n_tok; ++i) {
            ((int32_t *) lo->data)[i] = 100;
            ((int32_t *) hi->data)[i] = (int32_t) (n_kv - n_tok + i);
        }
        ggml_flash_attn_ext_add_kq_derived(fa, pos, lo, hi);
    }

    ggml_backend_ptr backend { ggml_backend_cpu_init() };
    ggml_backend_cpu_set_n_threads(backend.get(), 4);
    ggml_backend_cpu_set_use_ref(backend.get(), use_ref);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, fa);
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
    const float * out = (const float *) fa->data;
    return std::vector<float>(out, out + ggml_nelements(fa));
}

int main() {
    int n_fail = 0, n_test = 0;
    const char * names[] = { "plain", "kv_rows", "derived" };
    for (mask_form form : { MASK_PLAIN, MASK_ROWS, MASK_DERIVED }) {
        for (ggml_type type_k : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            for (ggml_type type_v : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
                for (int64_t gqa : { 4, 6, 8 }) {
                    for (int64_t n_tok : { 1, 2, 5, 8, 10, 11, 17 }) {
                        const auto ref = run(form, type_k, type_v, n_tok, gqa*n_head_kv, true);
                        const auto got = run(form, type_k, type_v, n_tok, gqa*n_head_kv, false);
                        double err = 0, sum = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            err += (got[i] - ref[i])*(got[i] - ref[i]);
                            sum += ref[i]*ref[i];
                        }
                        n_test++;
                        if (!(err/sum < 1e-6)) {
                            n_fail++;
                            printf("FAIL %-7s K %s V %s, %d query heads per KV head, %2d tokens: NMSE %g\n", names[form],
                                    ggml_type_name(type_k), ggml_type_name(type_v), (int) gqa, (int) n_tok, err/sum);
                        }
                    }
                }
            }
        }
    }
    printf("%d of %d ok\n", n_test - n_fail, n_test);
    return n_fail > 0;
}
