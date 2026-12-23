#include "fattn-paged-decode.cuh"

#if defined(GGML_USE_HIP)

#include "fattn-paged-decode-kernel.cuh"
#include "fattn-prefill-rdna4.cuh"
#include "fattn.cuh"

#include <cstdlib>

// Contiguous (not paged) K/V: the paged decode kernel can also attend an ordinary KV cache, but it is not the tree's
// decode kernel and its rounding differs, so a run without --kv-stream would not give the same greedy text as a build
// without kv-stream. It is therefore opt-in for contiguous K/V: GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1.
static bool pd_disabled() {
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_PAGED_DECODE_CONTIGUOUS");
        return !(e != nullptr && atoi(e) != 0);
    }();
    return disabled;
}

// Batches of up to this many query tokens (speculative verify) take the decode kernel: up to 5 tokens fill one 32-row
// tile, 6-8 take two. Larger ones take the chunked prefill when they have page runs (llama attaches them above
// llama_kv_stream::decode_max_tokens), and otherwise the decode kernel's row tiles for paged K/V or the stock kernels.
static constexpr int64_t PD_DECODE_MAX_NB = 8;

// Q4_0 K (with Q4_0 V) takes the decode kernel for paged K/V (kv-stream, where it is the only CUDA path). For
// contiguous K/V the stock kernels keep it unless GGML_CUDA_RDNA4_K_Q4_0=1, so that a plain q4_0 cache keeps the
// kernels it was measured with.
static bool pd_q4k_contiguous() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_RDNA4_K_Q4_0");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static pd_sync pd_get_sync(const ggml_tensor * dst) {
    pd_sync sync;
    if (const int32_t * tag = ggml_flash_attn_ext_get_tag(dst)) {
        sync.tag      = tag;
        sync.ready    = ggml_flash_attn_ext_get_ready(dst);
        sync.consumed = ggml_flash_attn_ext_get_consumed(dst);
    }
    if (const int32_t * waves = ggml_flash_attn_ext_get_waves(dst)) {
        sync.waves = waves;
        sync.slots = ggml_flash_attn_ext_kvs(dst)->wave_slots;
    }
    return sync;
}

static __global__ void pd_sync_wait(const pd_sync sync) {
    sync.wait();
    // Make the producer's writes visible to the kernels that follow on this stream.
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

static __global__ void pd_sync_release(const pd_sync sync) {
    sync.release();
}

// Shapes of the paged decode kernel, with up to max_nb query tokens.
static bool pd_is_derived_src(int i) {
    return i == GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS || i == GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO || i == GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI;
}

// the derived mask's inputs (all three, or none)
struct pd_derived {
    const int * cell_pos = nullptr;
    const int * tok_lo   = nullptr;
    const int * tok_hi   = nullptr;

    explicit pd_derived(const ggml_tensor * dst) {
        const ggml_tensor * cp = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
        if (cp) {
            cell_pos = (const int *) cp->data;
            tok_lo   = (const int *) dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO]->data;
            tok_hi   = (const int *) dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI]->data;
        }
    }
};

static bool pd_shapes_ok(int device, const ggml_tensor * dst, int64_t max_nb) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const bool          paged = ggml_flash_attn_ext_is_paged(dst);
    float params[3];
    memcpy(params, dst->op_params, sizeof(params)); // scale, max_bias, logit_softcap
    if (!GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) return false;
    if (Q->type != GGML_TYPE_F32) return false;
    // K/V pairs with an instance: Q8_0 K with Q4_0 or Q8_0 V, Q4_0 K with Q4_0 V
    const bool k_q8 = K->type == GGML_TYPE_Q8_0 && (V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q8_0);
    const bool k_q4 = K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0;
    if (!k_q8 && !k_q4) return false;
    if (k_q4 && !paged && !pd_q4k_contiguous()) return false;
    if (Q->ne[0] != PD_D || K->ne[0] != PD_D || V->ne[0] != PD_D) return false;
    if (Q->ne[1] < 1 || Q->ne[1] > max_nb || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (K->ne[2] < 1 || (Q->ne[2] != 6 * K->ne[2] && Q->ne[2] != 8 * K->ne[2]) || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) return false;
    // GQA 8 (Qwen3.6, Qwen4) only for paged K/V (kv-stream): contiguous K/V keeps the kernels it was measured with
    if (Q->ne[2] == 8 * K->ne[2] && !paged) return false;
    if (params[1] != 0.0f || params[2] != 0.0f) return false;
    // the kernels read Q, K, V, the packed or the derived mask and kv-stream's sources only: not sinks or the indexed bias
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] && i != GGML_FA_EXT_SRC_KV_STREAM && i != GGML_FA_EXT_SRC_KV_RING && !pd_is_derived_src(i)) return false;
    }
    // the derived mask: all three, I32, covering every logical column and every query token
    const ggml_tensor * cell_pos = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    const ggml_tensor * tok_lo   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO];
    const ggml_tensor * tok_hi   = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];
    if (cell_pos || tok_lo || tok_hi) {
        if (!cell_pos || !tok_lo || !tok_hi) return false;
        for (const ggml_tensor * t : { cell_pos, tok_lo, tok_hi }) {
            if (t->type != GGML_TYPE_I32 || !ggml_is_contiguous(t) || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
        }
        if (cell_pos->ne[0] < ggml_flash_attn_ext_n_kv(dst) || tok_lo->ne[0] < Q->ne[1] || tok_hi->ne[0] < Q->ne[1]) return false;
        // llama derives the mask for more than 8 query tokens only (kq_mask_derivable), so only the multi-tile decode
        // kernels (6 or more tokens) have a derived instance; fewer tokens stay with the other kernels
        if (Q->ne[1] <= 8) return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) return false;
    if (K->nb[1] % 16 || K->nb[2] % 16 || V->nb[1] % 16 || V->nb[2] % 16) return false;
    // page selection has instances for the f16 mask and the small batches of decode
    if (ggml_flash_attn_ext_selects(dst) && (Q->ne[1] > PD_DECODE_MAX_NB || cell_pos)) return false;
    if (Q->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    if (paged) {
        // the ring has the row layout of the pool (ggml_flash_attn_ext_set_kv_stream)
        if (ggml_get_op_params_i32(dst, GGML_FA_PARAM_PAGE_SIZE) != PD_PAGE) return false;
        if (K->ne[1] % PD_PAGE || ggml_flash_attn_ext_n_pages(dst) * PD_PAGE > INT32_MAX) return false;
    }
    return true;
}

bool ggml_cuda_fattn_paged_decode_enabled(int device, const ggml_tensor * dst) {
    const bool paged = ggml_flash_attn_ext_is_paged(dst);
    // Paged K/V has no other CUDA path, so the switch only applies to contiguous K/V, and only to a node kv-stream did
    // not build (no stream descriptor). The choice must not depend on the LSE output pointer: it can be set after the
    // graph is allocated, and the paged kernel's scratch is sized at allocation.
    if (!paged && pd_disabled() && ggml_flash_attn_ext_kvs_flags(dst) == 0) {
        return false;
    }
    // Paged K/V with more query tokens: row tiles, for the shapes the chunked prefill does not take (dispatched first).
    return pd_shapes_ok(device, dst, paged ? INT32_MAX : PD_DECODE_MAX_NB);
}

static int pd_prefill_chunk_pages() {
    static const int pages = [] {
        const char * env = getenv("GGML_CUDA_PREFILL_CHUNK");
        return std::max(1, (env ? atoi(env) : 6144) / PD_PAGE);
    }();
    return pages;
}

// A stock attention node over n_tok rows of K/V from row row0 of k_base/v_base (pool, ring or contiguous K/V; all share
// the row layout of dst's K/V) and mask columns from col0, writing its per-row log-sum-exp to lse.
struct pd_part {
    ggml_tensor k;
    ggml_tensor v;
    ggml_tensor mask;
    ggml_tensor dst;

    pd_part(const ggml_tensor * fa, const char * k_base, const char * v_base, int64_t row0, int64_t col0, int64_t n_tok,
            float * out, float * lse) {
        const ggml_tensor * K     = fa->src[1];
        const ggml_tensor * V     = fa->src[2];
        const ggml_tensor * mask_ = fa->src[3];

        k = *K;
        v = *V;
        k.view_src = v.view_src = nullptr;
        k.ne[1] = v.ne[1] = n_tok;
        k.data = (char *) k_base + row0*K->nb[1];
        v.data = (char *) v_base + row0*V->nb[1];

        // the mask columns of the part; rows keep their stride
        if (mask_) {
            mask = *mask_;
            mask.view_src = nullptr;
            mask.ne[0] = n_tok;
            mask.data = (char *) mask_->data + col0*mask_->nb[0];
        }

        dst = *fa;
        dst.src[GGML_FA_SRC_KVS]  = nullptr;
        dst.src[GGML_FA_SRC_RING] = nullptr;
        dst.src[1] = &k;
        dst.src[2] = &v;
        dst.src[3] = mask_ ? &mask : nullptr;
        dst.data = out;
        memset(dst.op_params + GGML_FA_PARAM_PAGE_SIZE, 0, sizeof(dst.op_params) - GGML_FA_PARAM_PAGE_SIZE*sizeof(int32_t));
        memcpy(dst.op_params + GGML_FA_PARAM_LSE, &lse, sizeof(lse));
    }
};

bool ggml_cuda_fattn_paged_prefill_enabled(int device, const ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const bool          paged = ggml_flash_attn_ext_is_paged(dst);
    // split attention is a decode feature (ggml_cuda_flash_attn_ext_paged_decode)
    if (Q->ne[1] <= PD_DECODE_MAX_NB || ggml_flash_attn_ext_get_split(dst)) {
        return false;
    }
    // paged K/V needs the runs. Contiguous K/V stays with ggml_cuda_flash_attn_ext, whose opt-in RDNA4 prefill kernel
    // (GGML_CUDA_PP_ATTN=1) splits it into the same parts.
    if (!paged || !ggml_flash_attn_ext_get_page_runs(dst)) {
        return false;
    }
    if (!pd_shapes_ok(device, dst, INT32_MAX) || dst->src[4]) {
        return false;
    }
    // the parts run pp_attn_q, which is built for GQA 6 only: GQA 8 (paged decode only) declines, and llama gathers the
    // pages for its prefill instead
    if (Q->ne[2] != 6 * dst->src[1]->ne[2]) {
        return false;
    }
    // the parts' float4 loads of Q (the same precondition as ggml_cuda_flash_attn_ext_prefill_rdna4_applies)
    if ((uintptr_t) Q->data % 16 != 0 || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0) {
        return false;
    }
    // The parts run pp_attn_q (ggml_cuda_pp_attn_part), which merges them by its own log-sum-exp. On this tree the
    // stock kernels hand back (max, rowsum) partials instead of a log-sum-exp, so they do not serve as parts here.
    // It reads the f16 mask or the derived one.
    return true;
}

// Scratch of the chunked prefill, after dst in its allocation (so that the graph reserves it): the merged log-sum-exp.
struct pd_prefill_scratch {
    size_t dst_size;
    size_t lse_size;

    pd_prefill_scratch(int device, const ggml_tensor * dst) {
        GGML_UNUSED(device);
        dst_size = GGML_PAD(ggml_nbytes(dst), 256);
        lse_size = GGML_PAD(dst->src[0]->ne[1]*dst->src[0]->ne[2]*sizeof(float), 256);
    }

    size_t total() const { return dst_size + lse_size; }
};

size_t ggml_cuda_fattn_paged_prefill_alloc_size(int device, const ggml_tensor * dst) {
    return pd_prefill_scratch(device, dst).total();
}

// Launch shape of the decode kernel, and its split partials after dst in dst's allocation.
struct pd_decode_shape {
    int n_kv, nb, n_heads, gqa, M_TILES, R, n_tiles, n_chunks, n_splits, chunks_per_split;
    size_t dst_size, o_size, ml_size, lse_size, w_size;

    pd_decode_shape(int device, const ggml_tensor * dst) {
        const ggml_tensor * Q     = dst->src[0];
        const ggml_tensor * K     = dst->src[1];
        n_kv     = (int) ggml_flash_attn_ext_n_kv(dst);
        nb       = (int) Q->ne[1];
        n_heads  = (int) K->ne[2];
        gqa      = (int) (Q->ne[2] / K->ne[2]);   // 6 or 8 (pd_shapes_ok)
        M_TILES  = nb * gqa <= 16 ? 1 : 2;
        R        = M_TILES * 16;
        n_tiles  = (nb * gqa + R - 1) / R; // more than one only for prefill
        n_chunks = (n_kv + PD_CHUNK - 1) / PD_CHUNK;

        // One resident wave of blocks: three 8-wave blocks per WGP (nsm counts WGPs on RDNA4). More splits add partial
        // traffic, fewer leave WGPs idle; this was fastest from 8k to 262k tokens.
        const int want = 3 * ggml_cuda_info().devices[device].nsm;
        n_splits = std::max(1, std::min(n_chunks, (want + n_heads * n_tiles - 1) / (n_heads * n_tiles)));
        chunks_per_split = (n_chunks + n_splits - 1) / n_splits;
        n_splits = (n_chunks + chunks_per_split - 1) / chunks_per_split;

        dst_size = GGML_PAD(ggml_nbytes(dst), 256);
        o_size   = GGML_PAD((size_t) n_splits * n_heads * n_tiles * R * PD_D * sizeof(float), 256);
        ml_size  = GGML_PAD((size_t) n_splits * n_heads * n_tiles * R * sizeof(float2), 256);
        // split attention: this part's log-sum-exp, for the merge; page selection: for the page weights, with the
        // chunks' own
        const bool sel = ggml_flash_attn_ext_selects(dst);
        lse_size = sel || ggml_flash_attn_ext_get_split(dst) ? GGML_PAD((size_t) nb * Q->ne[2] * sizeof(float), 256) : 0;
        w_size   = sel ? GGML_PAD((size_t) n_chunks * n_heads * n_tiles * R * sizeof(float), 256) : 0;
    }
};

size_t ggml_cuda_fattn_paged_decode_alloc_size(int device, const ggml_tensor * dst) {
    const pd_decode_shape sh(device, dst);
    return sh.dst_size + sh.o_size + sh.ml_size + sh.lse_size + sh.w_size;
}

// Split attention (ggml_flash_attn_ext_set_kv_stream, SPLIT): Q goes to the other processor before this part attends, and that
// part's result is merged into dst after it.

// Q [D, nb, n_q_heads] (strided) to q, contiguous
static __global__ void pd_split_q(const char * __restrict__ Q, const int64_t nb1, const int64_t nb2, float * __restrict__ q) {
    const int i = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    q[((int64_t) h*gridDim.x + i)*PD_D + t] = ((const float *) (Q + i*nb1 + h*nb2))[t];
    __threadfence_system();
}

static __global__ void pd_split_signal(const int32_t * tag, uint32_t * q_ready) {
    __threadfence_system();
    __hip_atomic_store(q_ready, (uint32_t) tag[1], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// bounded like pd_sync::wait: a part that never arrives is a bug
static __global__ void pd_split_wait(const int32_t * tag, const uint32_t * out_ready) {
    const uint32_t t = (uint32_t) tag[1];
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(out_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < t) {
        __builtin_amdgcn_s_sleep(2);
        if (wall_clock64() - t0 > PD_SYNC_TIMEOUT) {
            __builtin_trap();
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

// dst row (token i, head h) and lse merged with the other part's row, by log-sum-exp
static __global__ void pd_split_merge(char * __restrict__ dst, const int64_t nb1, const int64_t nb2, float * __restrict__ lse,
        const float * __restrict__ out, const float * __restrict__ out_lse) {
    const int i = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int64_t row = (int64_t) i*gridDim.y + h;
    float * acc = (float *) (dst + i*nb2 + h*nb1);
    const float L = lse[row];
    const float l = out_lse[row];
    const float m = fmaxf(L, l);
    __syncthreads(); // every thread has read lse[row]
    if (m == -INFINITY) {
        return; // neither part sees a key
    }
    const float wa = L == -INFINITY ? 0.0f : expf(L - m);
    const float wb = l == -INFINITY ? 0.0f : expf(l - m);
    acc[t] = ((wa > 0.0f ? wa*acc[t] : 0.0f) + (wb > 0.0f ? wb*out[row*PD_D + t] : 0.0f)) / (wa + wb);
    if (t == 0) {
        lse[row] = m + logf(wa + wb);
    }
}

void ggml_cuda_flash_attn_ext_paged_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    cudaStream_t stream = ctx.stream();

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    const pd_decode_shape sh(ctx.device, dst);
    const int n_kv = sh.n_kv, nb = sh.nb, n_heads = sh.n_heads, gqa = sh.gqa, M_TILES = sh.M_TILES, R = sh.R, n_tiles = sh.n_tiles;
    const int n_chunks = sh.n_chunks, n_splits = sh.n_splits, chunks_per_split = sh.chunks_per_split;

    const int32_t * table = ggml_flash_attn_ext_is_paged(dst) ? ggml_flash_attn_ext_get_pages(dst) : nullptr;
    const pd_kv kv_k = { (const char *) K->data, table, ggml_flash_attn_ext_get_ring_k(dst), (int64_t) K->nb[1], (int64_t) K->nb[2] };
    const pd_kv kv_v = { (const char *) V->data, table, ggml_flash_attn_ext_get_ring_v(dst), (int64_t) V->nb[1], (int64_t) V->nb[2] };
    pd_sync sync = pd_get_sync(dst);
    // with waves one launch per range of pages, each going on from the partial results of the one before; the ranges are
    // graph input, so a captured graph serves every step
    const int n_waves = std::max(1, ggml_flash_attn_ext_n_waves(dst));

    // reserved after dst by ggml_cuda_fattn_paged_decode_alloc_size()
    float  * O_part  = (float *)  ((char *) dst->data + sh.dst_size);
    float2 * ML_part = (float2 *) ((char *) O_part + sh.o_size);
    const bool sel   = ggml_flash_attn_ext_selects(dst);
    float  * W       = sel ? (float *) ((char *) ML_part + sh.ml_size + sh.lse_size) : nullptr;

    const ggml_fa_split * split = ggml_flash_attn_ext_get_split(dst);
    const int32_t * tag = ggml_flash_attn_ext_get_tag(dst);
    if (split) {
        // the other part starts as soon as Q is out
        pd_split_q<<<dim3(nb, Q->ne[2]), PD_D, 0, stream>>>((const char *) Q->data, Q->nb[1], Q->nb[2], split->q);
        pd_split_signal<<<1, 1, 0, stream>>>(tag, split->q_ready);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 grid(n_splits, n_heads, n_tiles);
    // the kernel indexes mask rows by K/V column; with the derived mask the packed one is not read
    const pd_derived der(dst);
    const bool use_mask = mask && !der.cell_pos;
    const char * mask_data = use_mask ? (const char *) mask->data : nullptr;
    const int64_t mask_nb1 = use_mask ? mask->nb[1] : 0;
    const bool vq8 = V->type == GGML_TYPE_Q8_0; // Q8_0 V variant; Q4_0 V otherwise
    const bool kq4 = K->type == GGML_TYPE_Q4_0; // Q4_0 K variant (Q4_0 V only, pd_shapes_ok); Q8_0 K otherwise
#define PD_ARGS (const char *) Q->data, Q->nb[1], Q->nb[2], kv_k, kv_v, sync, \
        mask_data, mask_nb1, der.cell_pos, der.tok_lo, der.tok_hi, scale, n_kv, nb, n_chunks, chunks_per_split, \
        O_part, ML_part, W
#define PD_LAUNCH_SEL(M, MT, G) do { \
    if (kq4)      { pd_partial<M, true, MT, false, false, true,  G, true><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
    else if (vq8) { pd_partial<M, true, MT, true,  false, false, G, true><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
    else          { pd_partial<M, true, MT, false, false, false, G, true><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
} while (0)
#define PD_LAUNCH_D(M, P, MT, D) do { \
    if (gqa == 8) { \
        if (kq4)      { pd_partial<M, P, MT, false, D, true, 8><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
        else if (vq8) { pd_partial<M, P, MT, true,  D, false, 8><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
        else          { pd_partial<M, P, MT, false, D, false, 8><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
    } else { \
        if (kq4)      { pd_partial<M, P, MT, false, D, true><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
        else if (vq8) { pd_partial<M, P, MT, true,  D><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
        else          { pd_partial<M, P, MT, false, D><<<grid, PD_NWARPS * 32, 0, stream>>>(PD_ARGS); } \
    } \
} while (0)
#define PD_LAUNCH(M, P, MT) PD_LAUNCH_D(M, P, MT, false)
    for (int wave = 0; wave < n_waves; ++wave) {
    sync.wave = wave;
    if (sel) {
        // the shapes below, paged and with the f16 mask
        if (M_TILES == 1) {
            if (gqa == 8) { PD_LAUNCH_SEL(1, 4, 8); } else { PD_LAUNCH_SEL(1, 4, 6); }
        } else if (nb <= 4) {
            if (gqa == 8) { PD_LAUNCH_SEL(2, 4, 8); } else { PD_LAUNCH_SEL(2, 4, 6); }
        } else {
            if (gqa == 8) { PD_LAUNCH_SEL(2, 8, 8); } else { PD_LAUNCH_SEL(2, 8, 6); }
        }
    } else if (n_tiles > 1) {
        // a 32-row tile spans at most 7 query tokens; the derived mask only comes with more than 8 query tokens
        if (der.cell_pos) {
            if (table) { PD_LAUNCH_D(2, true, 8, true); } else { PD_LAUNCH_D(2, false, 8, true); }
        } else {
            if (table) { PD_LAUNCH(2, true, 8); } else { PD_LAUNCH(2, false, 8); }
        }
    } else if (M_TILES == 1) {
        if (table) { PD_LAUNCH(1, true, 4); } else { PD_LAUNCH(1, false, 4); }
    } else if (nb <= 4) {
        if (table) { PD_LAUNCH(2, true, 4); } else { PD_LAUNCH(2, false, 4); }
    } else {
        // 5 query tokens (30 rows) in one 32-row tile
        if (table) { PD_LAUNCH(2, true, 8); } else { PD_LAUNCH(2, false, 8); }
    }
    if (sync.waves && sync.enabled()) {
        pd_sync_release<<<1, 1, 0, stream>>>(sync); // the wave's slot; without waves, pd_combine releases the ring
    }
    }
#undef PD_LAUNCH
#undef PD_LAUNCH_SEL
#undef PD_LAUNCH_D
#undef PD_ARGS
    CUDA_CHECK(cudaGetLastError());
    float * lse = nullptr;
    memcpy(&lse, dst->op_params + GGML_FA_PARAM_LSE, sizeof(lse));
    if ((split || sel) && !lse) {
        lse = (float *) ((char *) ML_part + sh.ml_size);
    }
    pd_combine<<<dim3(nb * gqa, n_heads), PD_D, 0, stream>>>(O_part, ML_part, n_splits, n_tiles * R,
        (char *) dst->data, dst->nb[1], dst->nb[2], sync.waves ? pd_sync() : sync, lse, gqa);
    CUDA_CHECK(cudaGetLastError());
    if (sel) {
        const ggml_fa_kv_stream * kvs = ggml_flash_attn_ext_kvs(dst);
        pd_page_weights<<<(int) ggml_flash_attn_ext_n_pages(dst), PD_NWARPS * 32, 0, stream>>>(W, lse, table, n_chunks, nb, gqa, n_heads,
            n_tiles * R, kvs->weights);
        pd_weights_signal<<<1, 1, 0, stream>>>((const int32_t *) dst->src[GGML_FA_SRC_KVS]->data, kvs->weights_ready);
        CUDA_CHECK(cudaGetLastError());
    }
    if (split) {
        pd_split_wait<<<1, 1, 0, stream>>>(tag, split->out_ready);
        pd_split_merge<<<dim3(nb, Q->ne[2]), PD_D, 0, stream>>>((char *) dst->data, dst->nb[1], dst->nb[2], lse,
            split->out, split->lse);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_flash_attn_ext_paged_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_fa_page_runs * runs = ggml_flash_attn_ext_get_page_runs(dst);
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(dst->ne[0] == PD_D && ggml_is_contiguous(dst));
    const int chunk = pd_prefill_chunk_pages();

    const pd_prefill_scratch scratch(ctx.device, dst);
    float * acc_lse = (float *) ((char *) dst->data + scratch.dst_size);

    pd_sync sync = pd_get_sync(dst);
    const bool waves = sync.waves != nullptr;
    if (!waves) {
        ggml_cuda_fattn_sync_wait(ctx, dst);
    }
    // the wave whose slot the next ring run is in: release the one before it, and wait for it
    int wave = -1;
    auto next_wave = [&](int w) {
        if (!waves || !sync.enabled() || w == wave) {
            return;
        }
        if (wave >= 0) {
            sync.wave = wave;
            pd_sync_release<<<1, 1, 0, stream>>>(sync);
        }
        if (w >= 0) {
            sync.wave = w;
            pd_sync_wait<<<1, 1, 0, stream>>>(sync);
        }
        CUDA_CHECK(cudaGetLastError());
        wave = w;
    };

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    // with the derived mask the packed one is not read (as in ggml_cuda_flash_attn_ext_prefill_rdna4); cell_pos is
    // indexed by logical column, so each part reads it from its first column
    const pd_derived der(dst);

    bool first = true;
    auto attend = [&](const char * k_base, const char * v_base, int64_t row0, int64_t col0, int64_t n_tok) {
        const pd_part part(dst, k_base, v_base, row0, col0, n_tok, nullptr, nullptr);
        const bool has_mask = part.dst.src[3] != nullptr && !der.cell_pos;
        ggml_cuda_pp_attn_part(stream, part.k.type, part.v.type,
            (const char *) Q->data, Q->nb[1], Q->nb[2],
            (const char *) part.k.data, part.k.nb[1], part.k.nb[2],
            (const char *) part.v.data, part.v.nb[1], part.v.nb[2],
            has_mask ? (const char *) part.mask.data : nullptr, has_mask ? part.mask.nb[1] : 0,
            der.cell_pos ? der.cell_pos + col0 : nullptr, der.tok_lo, der.tok_hi,
            (float *) dst->data, acc_lse, first, (int) Q->ne[1], (int) n_tok, (int) Q->ne[2], (int) part.k.ne[2], scale);
        first = false;
    };

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (runs) {
        const char * ring_k = ggml_flash_attn_ext_get_ring_k(dst);
        const char * ring_v = ggml_flash_attn_ext_get_ring_v(dst);
        for (int i = 0; i < runs->n; ++i) {
            const ggml_fa_page_run & r = runs->runs[i];
            GGML_ASSERT(r.pool || ring_k);
            if (!r.pool) {
                next_wave(r.wave);
            }
            for (int off = 0; off < r.n; off += chunk) {
                const int n = std::min(chunk, r.n - off);
                attend(r.pool ? (const char *) K->data : ring_k, r.pool ? (const char *) V->data : ring_v,
                        (int64_t) (r.pos + off)*PD_PAGE, (int64_t) (r.page + off)*PD_PAGE, (int64_t) n*PD_PAGE);
            }
        }
    } else {
        const int64_t n_kv = K->ne[1];
        for (int64_t t0 = 0; t0 < n_kv; t0 += (int64_t) chunk*PD_PAGE) {
            attend((const char *) K->data, (const char *) V->data, t0, t0, std::min<int64_t>((int64_t) chunk*PD_PAGE, n_kv - t0));
        }
    }
    GGML_ASSERT(!first && "paged prefill without K/V");

    if (waves) {
        next_wave(-1);
    } else {
        ggml_cuda_fattn_sync_release(ctx, dst);
    }
}

void ggml_cuda_fattn_sync_wait(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const pd_sync sync = pd_get_sync(dst);
    if (sync.enabled()) {
        pd_sync_wait<<<1, 1, 0, ctx.stream()>>>(sync);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_fattn_sync_release(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const pd_sync sync = pd_get_sync(dst);
    if (sync.enabled()) {
        pd_sync_release<<<1, 1, 0, ctx.stream()>>>(sync);
        CUDA_CHECK(cudaGetLastError());
    }
}

#else

bool ggml_cuda_fattn_paged_decode_enabled(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

void ggml_cuda_flash_attn_ext_paged_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("paged decode attention is only built for HIP");
}

bool ggml_cuda_fattn_paged_prefill_enabled(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

void ggml_cuda_flash_attn_ext_paged_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("paged prefill attention is only built for HIP");
}

size_t ggml_cuda_fattn_paged_prefill_alloc_size(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    return ggml_nbytes(dst);
}

size_t ggml_cuda_fattn_paged_decode_alloc_size(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    return ggml_nbytes(dst);
}

void ggml_cuda_fattn_sync_wait(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_ASSERT(!ggml_flash_attn_ext_get_tag(dst) && "flash attention sync is only built for HIP");
}

void ggml_cuda_fattn_sync_release(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
}

#endif // defined(GGML_USE_HIP)
