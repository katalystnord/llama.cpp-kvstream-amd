#pragma once

// Decode attention over contiguous or paged K/V for Q8_0 K and Q4_0 or Q8_0 V (template VQ8), or Q4_0 K and Q4_0 V
// (template KQ4, for a rotated q4_0 cache), head size 256, GQA 6, 1-8 query tokens, RDNA4 WMMA. The Q8_0 V variant
// exists for coding work, where a Q4_0 V cache measurably hurt the model's reasoning. Plain HIP (no ggml dependencies);
// ggml's dispatch lives in fattn-paged-decode.cu.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#if defined(__gfx1200__) || defined(__gfx1201__)
#define PD_RDNA4 1
#else
#define PD_RDNA4 0
#endif

// Split-K flash decoding over 64-token chunks. One block = one KV head x a range of chunks, 8 waves of 32.
// Rows are (query token, GQA head) pairs, packed into one or two 16-row WMMA tiles (nb * 6 <= 32).
//
// Per chunk:
//   1. raw Q8_0 (or Q4_0) K rows and Q4_0 (or Q8_0) V rows go to LDS (coalesced 16 B loads; the next chunk is prefetched into
//      registers), the Q4_0 V scales also to a token-contiguous array (Q8_0 V reads its scales from the rows);
//   2. S = Q K^T with WMMA, K dequantized to f16 while building the B fragments; wave w owns 16 tokens of one m-tile;
//   3. online softmax by row through LDS (P stored as f16, per-row rescale factor);
//   4. O += P V with WMMA, V dequantized while gathering B fragments; wave w owns 32 output dims.
// A second kernel combines the splits.

static constexpr int PD_D      = 256;
static constexpr int PD_GQA    = 6;                        // Qwen3.8 (24/4); GQA 8 (Qwen3.6, Qwen4: 16/2) also has instances
static constexpr int PD_CHUNK  = 64;
static constexpr int PD_PAGE   = 256;
static constexpr int PD_NWARPS = 8;
static constexpr int PD_SKIP   = INT32_MIN;                // GGML_FA_PAGE_SKIP: a table entry of a page nobody attends
static constexpr int PD_QK     = 32;                       // Q8_0 and Q4_0 block size
static constexpr int PD_Q8_BLK = 34;                       // Q8_0 block bytes
static constexpr int PD_Q4_BLK = 18;                       // Q4_0 block bytes
static constexpr int PD_Q8_ROW = PD_D / PD_QK * PD_Q8_BLK; // 272 B (a Q8_0 row)
static constexpr int PD_Q4_ROW = PD_D / PD_QK * PD_Q4_BLK; // 144 B (a Q4_0 row)

static_assert(PD_Q8_ROW % 16 == 0 && PD_Q4_ROW % 16 == 0, "rows must allow 16 B loads");

// Rows of one KV head. Without a table, token t lives at base + t * nb1 + head * nb2. With one, entry e = table[t / 256]
// is either a pool page (e >= 0: row e * 256 + t % 256 of base) or a ring page (e < 0: row (-1 - e) * 256 + t % 256 of
// ring). Pool and ring share the row layout (nb1, nb2).
struct pd_kv {
    const char *    base;
    const int32_t * table = nullptr;
    const char *    ring  = nullptr;
    int64_t         nb1;
    int64_t         nb2;

    // Address of token t0's row for `head`, where t0 starts a chunk: a chunk never straddles a page, so the page is
    // resolved once per chunk (a uniform load); rows within it are t0's row + r * nb1.
    __device__ __forceinline__ const char * chunk(const int t0, const int head) const {
        const int e = table[t0 / PD_PAGE];
        const char * src = e >= 0 ? base : ring;
        const int64_t page = e >= 0 ? e : -1 - e;
        return src + (page * PD_PAGE + t0 % PD_PAGE) * nb1 + head * nb2;
    }

    // Per-row form for contiguous K/V (the form the nb = 3-4 variant compiled best with at the VGPR limit).
    __device__ __forceinline__ const char * row(const int t, const int head) const {
        return base + (int64_t) t * nb1 + head * nb2;
    }
};

static constexpr uint64_t PD_SYNC_TIMEOUT = 60ull * 100000000ull; // 60 s of wall_clock64()

// K/V written by another queue (ggml_flash_attn_ext_set_kv_stream, SYNC): the copy queue publishes *ready >= tag once the data has
// landed; the combine kernel publishes *consumed = tag once every block has read it. Flags are monotonic and compared
// with >=, so a producer running ahead never aliases a later step's value onto an earlier one. The tag is a graph input
// in device memory, so one captured graph serves every step. Disabled when `ready` is null.
//
// With waves (GGML_FA_KV_STREAM_WAVES) one kernel attends one range of pages: waves[0] is the number of the op's first
// wave, waves[1 + i] the page where range i ends, `wave` the range of this kernel. Its number names the slot of the ring
// it reads and, plus one, the value its flags wait for and get. All of it is graph input too.
struct pd_sync {
    const int32_t *  tag      = nullptr;
    const uint32_t * ready    = nullptr;
    uint32_t *       consumed = nullptr;
    const int32_t *  waves    = nullptr;
    int              slots    = 0;
    int              wave     = 0;

    __device__ __forceinline__ int page0() const { return wave > 0 ? waves[wave] : 0; }
    __device__ __forceinline__ int page1() const { return waves[1 + wave]; }

    __device__ __forceinline__ uint32_t value() const { return waves ? (uint32_t) waves[0] + wave + 1 : (uint32_t) *tag; }
    __device__ __forceinline__ uint32_t slot()  const { return waves ? ((uint32_t) waves[0] + wave) % slots : 0; }

    __host__ __device__ __forceinline__ bool enabled() const { return ready != nullptr; }

    // Bounded: a producer that never publishes is a bug, so trap (the process fails with a GPU exception) instead of
    // blocking the queue forever. wall_clock64() counts at 100 MHz on RDNA.
    __device__ __forceinline__ void wait() const {
        const uint32_t t = value();
        const uint32_t * flag = ready + slot();
        const uint64_t t0 = wall_clock64();
        // (wave numbers wrap after some weeks of streaming)
        while ((int32_t) (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - t) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > PD_SYNC_TIMEOUT) {
                __builtin_trap();
            }
        }
    }

    __device__ __forceinline__ void release() const {
        if (waves && page0() >= page1()) {
            return; // an empty range has no slot
        }
        __hip_atomic_store(consumed + slot(), value(), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
};

#if PD_RDNA4
typedef _Float16 pd_half8  __attribute__((ext_vector_type(8)));
typedef float    pd_float8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ pd_float8 pd_wmma(const pd_half8 a, const pd_half8 b, const pd_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

// Packed dequantization: 0x6400 is half(1024); OR-ing a byte b < 1024 into the mantissa gives half(1024 + b).
static __device__ __forceinline__ half2 pd_i8x2(const uint32_t b0, const uint32_t b1) { // two int8 as half2
    const uint32_t u = 0x64006400u | ((b0 ^ 0x80u) & 0xFFu) | (((b1 ^ 0x80u) & 0xFFu) << 16);
    return __hsub2(*(const half2 *) &u, __halves2half2(__float2half(1152.0f), __float2half(1152.0f)));
}
static __device__ __forceinline__ half2 pd_u4x2(const uint32_t n0, const uint32_t n1) { // two nibbles - 8 as half2
    const uint32_t u = 0x64006400u | n0 | (n1 << 16);
    return __hsub2(*(const half2 *) &u, __halves2half2(__float2half(1032.0f), __float2half(1032.0f)));
}

// PAGED selects table addressing at compile time, so contiguous K/V carries no table logic.
// Rows are split into tiles of R along grid z (prefill: many query tokens); MT bounds the query tokens one tile spans.
// DER: the derived kq mask instead of the f16 one (a separate instance, so that the others keep their registers)
// KQ4: Q4_0 K (only instantiated with Q4_0 V, VQ8 = false) instead of Q8_0 K.
// SEL: page selection (PAGED only): chunks of pages with a PD_SKIP entry are passed over, and each attended chunk's
// log-sum-exp per row goes to W, [n_chunks][n_heads][n_tiles][R] (pd_page_weights makes page weights of them).
template <int M_TILES, bool PAGED, int MT = 4, bool VQ8 = false, bool DER = false, bool KQ4 = false, int GQA = PD_GQA, bool SEL = false>
#ifndef PD_MIN_WAVES_PER_SIMD
#define PD_MIN_WAVES_PER_SIMD 6 // keeps every variant at <= 240 VGPRs: 3 blocks of 8 waves per WGP (P-3: the ring variant
                                 // otherwise reached 256 VGPRs, occupancy 5, and lost about 10%)
#endif
// HIP reads the second argument as minimum waves per SIMD (EU), which caps VGPRs at 1536 / waves.
__launch_bounds__(PD_NWARPS * 32, PD_MIN_WAVES_PER_SIMD)
static __global__ void pd_partial(
        const char * __restrict__ Q, const int64_t q_nb1, const int64_t q_nb2,
        const pd_kv K, const pd_kv V, const pd_sync sync,
        const char * __restrict__ mask, const int64_t mask_nb1,
        const int * __restrict__ cell_pos, const int * __restrict__ tok_lo, const int * __restrict__ tok_hi,
        const float scale, const int n_kv, const int nb, const int n_chunks, const int chunks_per_split,
        float * __restrict__ O_part, float2 * __restrict__ ML_part, float * __restrict__ W) {
#if PD_RDNA4
    static_assert(PAGED || !SEL, "only paged K/V has pages to select");
    constexpr int R   = M_TILES * 16;          // rows
    constexpr int TPR = PD_NWARPS * 32 / R;    // softmax threads per row
    constexpr int TOK = PD_CHUNK / TPR;        // tokens per softmax thread
    constexpr int V_BLK   = VQ8 ? PD_Q8_BLK : PD_Q4_BLK;
    constexpr int V_ROW   = PD_D / PD_QK * V_BLK;                                       // 272 or 144 B
    constexpr int V_VEC   = V_ROW / 16;                                                 // 17 or 9 x 16 B
    constexpr int V_LOADS = (PD_CHUNK * V_VEC + PD_NWARPS * 32 - 1) / (PD_NWARPS * 32); // 5 or 3
    static_assert(V_ROW % 16 == 0, "rows must allow 16 B loads");
    constexpr int K_BLK   = KQ4 ? PD_Q4_BLK : PD_Q8_BLK;
    constexpr int K_ROW   = PD_D / PD_QK * K_BLK;                                       // 272 or 144 B
    constexpr int K_VEC   = K_ROW / 16;                                                 // 17 or 9 x 16 B
    constexpr int K_LOADS = (PD_CHUNK * K_VEC + PD_NWARPS * 32 - 1) / (PD_NWARPS * 32); // 5 or 3
    static_assert(K_ROW % 16 == 0, "rows must allow 16 B loads");

    __shared__ __align__(16) char      Kr[PD_CHUNK * K_ROW];
    __shared__ __align__(16) char      Vr[PD_CHUNK * V_ROW];
    __shared__ __align__(16) half      Vs[VQ8 ? 8 : PD_D / PD_QK * PD_CHUNK]; // Q4_0 V scales by block, then token
    __shared__ __align__(16) float     Ss[R * PD_CHUNK];
    __shared__ __align__(16) _Float16  Ps[R * PD_CHUNK];
    __shared__                float    alpha_s[R];
    __shared__ __align__(16) half      Ms[MT * PD_CHUNK]; // mask rows of the chunk, one per query token of the tile

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int head = blockIdx.y;                // KV head
    const int split = blockIdx.x;
    int cps = chunks_per_split;
    int cb = 0, ce = n_chunks;
    // a wave: the chunks of its pages, over the same splits
    if (PAGED && sync.waves) {
        cb  = sync.page0() * (PD_PAGE / PD_CHUNK);
        ce  = min(n_chunks, sync.page1() * (PD_PAGE / PD_CHUNK));
        cps = (ce - cb + (int) gridDim.x - 1) / (int) gridDim.x;
    }
    const int c0 = cb + split * cps;
    const int c1 = min(ce, c0 + cps);
    // the first chunk from c on that this block attends (c1: none)
    auto attended = [&](int c) {
        if constexpr (SEL) {
            while (c < c1 && K.table[c * PD_CHUNK / PD_PAGE] == PD_SKIP) {
                c = (c * PD_CHUNK / PD_PAGE + 1) * (PD_PAGE / PD_CHUNK);
            }
            c = min(c, c1);
        }
        return c;
    };
    const int row0 = blockIdx.z * R;                    // first row of the tile
    const int tok0 = row0 / GQA;                     // its query token
    const int n_rows = min(R, nb * GQA - row0);      // valid rows of the tile

    // S phase: wave -> (m-tile, 16-token n-tile). Q fragments stay in registers.
    const int s_mt = warp / 4;
    const int s_nt = warp % 4;
    const bool s_active = s_mt < M_TILES;
    pd_half8 Qa[PD_D / 16];
    {
        const int r = s_mt * 16 + lane % 16;
        const bool valid = s_active && r < n_rows;
        const int g = row0 + r;
        const float4 * q = valid ? (const float4 *) (Q + (g / GQA) * q_nb1 + (head * GQA + g % GQA) * q_nb2) : nullptr;
#pragma unroll
        for (int ks = 0; ks < PD_D / 16; ++ks) {
            const int d0 = ks * 16 + 8 * (lane / 16);
            const float4 lo = valid ? q[d0 / 4 + 0] : make_float4(0, 0, 0, 0);
            const float4 hi = valid ? q[d0 / 4 + 1] : make_float4(0, 0, 0, 0);
            Qa[ks] = pd_half8{(_Float16) (lo.x * scale), (_Float16) (lo.y * scale), (_Float16) (lo.z * scale), (_Float16) (lo.w * scale),
                              (_Float16) (hi.x * scale), (_Float16) (hi.y * scale), (_Float16) (hi.z * scale), (_Float16) (hi.w * scale)};
        }
    }

    // Softmax phase: TPR consecutive threads per row.
    const int sm_row = tid / TPR;
    const int sm_sub = tid % TPR;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    // PV phase: wave -> 32 output dims.
    pd_float8 O[M_TILES][2];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            O[mt][dt] = pd_float8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    uint4 kreg[K_LOADS];
    uint4 vreg[V_LOADS];
    // Mask values travel with K/V: a separate global read in the S phase would wait for the whole prefetch
    // (vmcnt waits are in order).
    constexpr int M_LOADS = MT * PD_CHUNK / (PD_NWARPS * 32);
    half mreg[M_LOADS];
    // Blocks that read data from another queue wait once, before any load: with a table only those whose chunks reach
    // a ring page. (Waiting inside the chunk loop put a conditional barrier and a system-scope fence between the
    // prefetch and its use, which cost about 6% on every layer even when nothing was streamed.)
    if (sync.enabled()) {
        bool need = !PAGED;
        if (PAGED) {
            for (int p = c0 * PD_CHUNK / PD_PAGE; c0 < c1 && p <= ((c1 - 1) * PD_CHUNK) / PD_PAGE; ++p) {
                need |= K.table[p] < 0 && (!SEL || K.table[p] != PD_SKIP);
            }
        }
        if (need) {
            if (tid == 0) {
                sync.wait();
            }
            __syncthreads();
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
        }
    }
    auto fetch = [&](const int c) {
        const char * kc = PAGED ? K.chunk(c * PD_CHUNK, head) : nullptr;
        const char * vc = PAGED ? V.chunk(c * PD_CHUNK, head) : nullptr;
#pragma unroll
        for (int j = 0; j < K_LOADS; ++j) {
            const int i = tid + j * PD_NWARPS * 32;
            const int r = i / K_VEC, col = i % K_VEC;
            const int t = c * PD_CHUNK + r;
            kreg[j] = i < PD_CHUNK * K_VEC && t < n_kv ? ((const uint4 *) (PAGED ? kc + r * K.nb1 : K.row(t, head)))[col] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < V_LOADS; ++j) {
            const int i = tid + j * PD_NWARPS * 32;
            const int r = i / V_VEC, col = i % V_VEC;
            const int t = c * PD_CHUNK + r;
            vreg[j] = i < PD_CHUNK * V_VEC && t < n_kv ? ((const uint4 *) (PAGED ? vc + r * V.nb1 : V.row(t, head)))[col] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < M_LOADS; ++j) {
            const int i = tid + j * PD_NWARPS * 32;
            const int q = tok0 + i / PD_CHUNK, t = c * PD_CHUNK + i % PD_CHUNK;
            // the derived mask (their src 8 to 10), when given, instead: key t is visible to token q when
            // tok_lo[q] <= cell_pos[t] <= tok_hi[q] (INT32_MIN: an empty or foreign cell); t indexes the logical K/V
            // column, as cell_pos does
            if constexpr (DER) {
                const bool vis = q < nb && t < n_kv ? cell_pos[t] >= tok_lo[q] && cell_pos[t] <= tok_hi[q] : true;
                mreg[j] = vis ? __float2half(0.0f) : __float2half(-INFINITY);
            } else {
                mreg[j] = mask && q < nb && t < n_kv ? ((const half *) (mask + q * mask_nb1))[t] : __float2half(0.0f);
            }
        }
    };

    int c_next = attended(c0);
    if (c_next < c1) {
        fetch(c_next);
    }
    for (int c = c_next; c < c1; c = c_next) {
        // 1. registers -> LDS, then prefetch the next chunk.
#pragma unroll
        for (int j = 0; j < K_LOADS; ++j) {
            const int i = tid + j * PD_NWARPS * 32;
            if (i < PD_CHUNK * K_VEC) ((uint4 *) Kr)[i] = kreg[j];
        }
#pragma unroll
        for (int j = 0; j < V_LOADS; ++j) {
            const int i = tid + j * PD_NWARPS * 32;
            if (i < PD_CHUNK * V_VEC) {
                ((uint4 *) Vr)[i] = vreg[j];
                // Q4_0: 16 B piece v of a row holds the scale of block v at byte 2 * v (v < 8; piece 8 holds none)
                const int r = i / V_VEC, v = i % V_VEC;
                if (!VQ8 && v < PD_D / PD_QK) {
                    const uint32_t w = v < 2 ? vreg[j].x : v < 4 ? vreg[j].y : v < 6 ? vreg[j].z : vreg[j].w;
                    const uint16_t s = (uint16_t) (v % 2 ? w >> 16 : w);
                    Vs[v * PD_CHUNK + r] = *(const half *) &s;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < M_LOADS; ++j) {
            Ms[tid + j * PD_NWARPS * 32] = mreg[j];
        }
        __syncthreads();
        c_next = attended(c + 1);
        if (c_next < c1) {
            fetch(c_next);
        }

        // 2. S = Q K^T for this wave's tile.
        if (s_active) {
            pd_float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int n = s_nt * 16 + lane % 16;
            const char * krow = Kr + n * K_ROW;
#pragma unroll
            for (int ks = 0; ks < PD_D / 16; ++ks) {
                const int blk = ks / 2;
                half2 b2[4];
                if constexpr (KQ4) {
                    // Q4_0: byte 2 + i of a block holds dim i (low nibble) and dim i + 16 (high nibble). The fragment's
                    // dims 16 * (ks % 2) + 8 * (lane / 16) + 0..7 of the block are the low (ks even) or high (ks odd)
                    // nibbles of bytes 8 * (lane / 16) + 0..7, read like the Q8_0 quants below (aligned words, a
                    // constant shift; rows are 144 B, so 16 B aligned in LDS).
                    const int sh  = (blk * PD_Q4_BLK + 2) % 8;
                    const uint64_t * w = (const uint64_t *) (krow + blk * PD_Q4_BLK + 2 - sh + 8 * (lane / 16));
                    const uint64_t q4 = (sh == 0 ? w[0] : (w[0] >> (8 * sh)) | (w[1] << (64 - 8 * sh))) >> (4 * (ks % 2));
                    const half d = *(const half *) (krow + blk * PD_Q4_BLK);
                    const half2 d2 = __halves2half2(d, d);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t w2 = (uint32_t) (q4 >> (16 * j));
                        b2[j] = __hmul2(pd_u4x2(w2 & 0x0F, (w2 >> 8) & 0x0F), d2);
                    }
                } else {
                    // The fragment's 8 quants (dims ks * 16 + 8 * (lane / 16) + 0..7, block ks / 2) start at an even byte o
                    // of the row; o % 8 depends on the block alone, so they come from the two aligned 8-byte words at
                    // o - o % 8 with a constant shift instead of four 2-byte reads.
                    const int sh  = (blk * PD_Q8_BLK + 2) % 8;
                    const uint64_t * w = (const uint64_t *) (krow + blk * PD_Q8_BLK + 2 - sh + 16 * (ks % 2) + 8 * (lane / 16));
                    const uint64_t q8 = sh == 0 ? w[0] : (w[0] >> (8 * sh)) | (w[1] << (64 - 8 * sh));
                    const half d = *(const half *) (krow + blk * PD_Q8_BLK);
                    const half2 d2 = __halves2half2(d, d);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t w2 = (uint32_t) (q8 >> (16 * j));
                        b2[j] = __hmul2(pd_i8x2(w2, w2 >> 8), d2);
                    }
                }
                acc = pd_wmma(Qa[ks], *(const pd_half8 *) b2, acc);
            }
            const int t_kv = c * PD_CHUNK + n;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r = s_mt * 16 + 8 * (lane / 16) + l;
                Ss[r * PD_CHUNK + n] = r < n_rows && t_kv < n_kv ? acc[l] + __half2float(Ms[((row0 + r) / GQA - tok0) * PD_CHUNK + n]) : -INFINITY;
            }
        }
        __syncthreads();

        // 3. Online softmax by row.
        {
            const float * srow = Ss + sm_row * PD_CHUNK + sm_sub * TOK;
            float s[TOK];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < TOK; ++j) {
                s[j] = srow[j];
                mx = fmaxf(mx, s[j]);
            }
#pragma unroll
            for (int o = TPR / 2; o > 0; o /= 2) {
                mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            }
            const float m_new = fmaxf(m_run, mx);
            float sum = 0.0f;
            _Float16 * prow = Ps + sm_row * PD_CHUNK + sm_sub * TOK;
#pragma unroll
            for (int j = 0; j < TOK; ++j) {
                const float p = m_new == -INFINITY ? 0.0f : __expf(s[j] - m_new);
                sum += p;
                prow[j] = (_Float16) p;
            }
#pragma unroll
            for (int o = TPR / 2; o > 0; o /= 2) {
                sum += __shfl_xor(sum, o, 32);
            }
            const float alpha = m_new == -INFINITY ? 1.0f : __expf(m_run - m_new);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            if (sm_sub == 0) {
                alpha_s[sm_row] = alpha;
                if constexpr (SEL) {
                    W[(((int64_t) c * gridDim.y + head) * gridDim.z + blockIdx.z) * R + sm_row] =
                        sum > 0.0f && sm_row < n_rows ? m_run + logf(sum) : -INFINITY;
                }
            }
        }
        __syncthreads();

        // 4. O = O * alpha + P V for this wave's 32 dims.
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float a = alpha_s[mt * 16 + 8 * (lane / 16) + l];
                O[mt][0][l] *= a;
                O[mt][1][l] *= a;
            }
        }
#pragma unroll
        for (int ks = 0; ks < PD_CHUNK / 16; ++ks) {
            const int k0 = ks * 16 + 8 * (lane / 16);
            pd_half8 a[M_TILES];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                a[mt] = *(const pd_half8 *) (Ps + (mt * 16 + lane % 16) * PD_CHUNK + k0);
            }
            if constexpr (VQ8) {
                // Q8_0 V: the wave's 32 dims are block `warp`; byte 2 + 16 * dt + lane % 16 of the block is dim
                // 16 * dt + lane % 16. Token k0 + 2j and k0 + 2j + 1 share a half2, scaled by their blocks' d.
                half2 s2[4];
                const char * blk[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    blk[j] = Vr + (k0 + j) * V_ROW + warp * PD_Q8_BLK;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s2[j] = __halves2half2(*(const half *) blk[2*j + 0], *(const half *) blk[2*j + 1]);
                }
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int o = 2 + 16 * dt + lane % 16;
                    half2 b2[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        b2[j] = __hmul2(pd_i8x2((uint8_t) blk[2*j + 0][o], (uint8_t) blk[2*j + 1][o]), s2[j]);
                    }
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        O[mt][dt] = pd_wmma(a[mt], *(const pd_half8 *) b2, O[mt][dt]);
                    }
                }
            } else {
                // The wave's 32 dims are block `warp`: byte lane % 16 holds dims lane % 16 (low nibble, dt 0) and lane % 16 + 16
                // (high nibble, dt 1). The scales of the 8 tokens are one read of Vs.
                uint32_t xb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const char * blk0 = Vr + (k0 + 2*j + 0) * V_ROW + warp * PD_Q4_BLK;
                    const char * blk1 = Vr + (k0 + 2*j + 1) * V_ROW + warp * PD_Q4_BLK;
                    xb[j] = (uint32_t) (uint8_t) blk0[2 + lane % 16] | ((uint32_t) (uint8_t) blk1[2 + lane % 16] << 8);
                }
                const uint4 sv = *(const uint4 *) (Vs + warp * PD_CHUNK + k0);
                const half2 s2[4] = { *(const half2 *) &sv.x, *(const half2 *) &sv.y, *(const half2 *) &sv.z, *(const half2 *) &sv.w };
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int shift = dt * 4;
                    half2 b2[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t q0 = (xb[j] >> shift) & 0x0F;
                        const uint32_t q1 = (xb[j] >> (8 + shift)) & 0x0F;
                        b2[j] = __hmul2(pd_u4x2(q0, q1), s2[j]);
                    }
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        O[mt][dt] = pd_wmma(a[mt], *(const pd_half8 *) b2, O[mt][dt]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Partial results for valid rows: unnormalized O plus (max, sum) per row.
    const int64_t base = (((int64_t) split * gridDim.y + head) * gridDim.z + blockIdx.z) * R;

    // After the first wave they are merged into those of the waves before: here and not at the start of the block, so that
    // the chunk loop keeps its registers (the variants are at the limit for 6 waves per SIMD).
    const bool merge = PAGED && sync.waves && sync.wave > 0;
    if (merge) {
        if (sm_sub == 0) {
            const float2 ml = sm_row < n_rows ? ML_part[base + sm_row] : make_float2(-INFINITY, 0.0f);
            const float m = fmaxf(ml.x, m_run);
            const float a0 = ml.x  == -INFINITY ? 0.0f : __expf(ml.x  - m);
            const float a1 = m_run == -INFINITY ? 0.0f : __expf(m_run - m);
            l_run = a0 * ml.y + a1 * l_run;
            m_run = m;
            Ss[sm_row]     = a0;
            Ss[R + sm_row] = a1;
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int dim = warp * 32 + dt * 16 + lane % 16;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r = mt * 16 + 8 * (lane / 16) + l;
                if (r < n_rows) {
                    float * o = O_part + (base + r) * PD_D + dim;
                    *o = merge ? Ss[r] * *o + Ss[R + r] * O[mt][dt][l] : O[mt][dt][l];
                }
            }
        }
    }
    if (sm_sub == 0 && sm_row < n_rows) {
        ML_part[base + sm_row] = make_float2(m_run, l_run);
    }
#endif // PD_RDNA4
}

// The attention weight of one page per block, summed over the query rows: exp(chunk log-sum-exp - row log-sum-exp) over
// the page's chunks (pd_partial, SEL), one thread per query row.
static __global__ void pd_page_weights(const float * __restrict__ W, const float * __restrict__ lse, const int32_t * __restrict__ table,
        const int n_chunks, const int nb, const int gqa, const int n_heads, const int tile_rows, float * __restrict__ weights) {
    const int page = blockIdx.x;
    const int tid  = threadIdx.x;
    __shared__ float part[PD_NWARPS];

    float w = 0.0f;
    const bool skip = table[page] == PD_SKIP;
    for (int i = tid; !skip && i < nb * gqa * n_heads; i += PD_NWARPS * 32) {
        const int r = i % (nb * gqa), head = i / (nb * gqa);
        const float l = lse[(r / gqa) * (n_heads * gqa) + head * gqa + r % gqa];
        for (int c = page * (PD_PAGE / PD_CHUNK); l != -INFINITY && c < min(n_chunks, (page + 1) * (PD_PAGE / PD_CHUNK)); ++c) {
            w += expf(W[((int64_t) c * n_heads + head) * tile_rows + r] - l);
        }
    }
    for (int o = 16; o > 0; o /= 2) {
        w += __shfl_xor(w, o, 32);
    }
    if (tid % 32 == 0) {
        part[tid / 32] = w;
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < PD_NWARPS; ++i) {
            w += part[i];
        }
        weights[page] = skip ? -1.0f : w;
        __threadfence_system();
    }
}

static __global__ void pd_weights_signal(const int32_t * tag, uint32_t * ready) {
    __threadfence_system();
    __hip_atomic_store(ready, (uint32_t) tag[2], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One block per (row, KV head), one thread per output dim. With lse, also the row's log-sum-exp (max + log(rowsum),
// -inf for a fully masked row) at lse[token*n_q_heads + q_head], as the other FA kernels write it.
static __global__ void pd_combine(
        const float * __restrict__ O_part, const float2 * __restrict__ ML_part, const int n_splits, const int R,
        char * __restrict__ dst, const int64_t dst_nb1, const int64_t dst_nb2, const pd_sync sync,
        float * __restrict__ lse, const int gqa) {
    // Every partial block has finished (stream order), so the data they read is free again.
    if (sync.consumed && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        sync.release();
    }
    const int r = blockIdx.x;
    const int head = blockIdx.y;
    const int n_heads = gridDim.y;
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        M = fmaxf(M, ML_part[((int64_t) s * n_heads + head) * R + r].x);
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int64_t i = ((int64_t) s * n_heads + head) * R + r;
        const float2 ml = ML_part[i];
        const float w = ml.x == -INFINITY ? 0.0f : expf(ml.x - M);
        num += w * O_part[i * PD_D + threadIdx.x];
        den += w * ml.y;
    }
    float * out = (float *) (dst + (r / gqa) * dst_nb2 + (head * gqa + r % gqa) * dst_nb1);
    out[threadIdx.x] = den == 0.0f ? 0.0f : num / den; // a fully masked row is 0, as in the CPU reference and pd_merge
    if (lse && threadIdx.x == 0) {
        lse[(r / gqa) * (n_heads * gqa) + head * gqa + r % gqa] = den == 0.0f ? -INFINITY : M + logf(den);
    }
}
