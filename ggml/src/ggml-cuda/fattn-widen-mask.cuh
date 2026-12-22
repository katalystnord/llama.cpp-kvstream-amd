// a piece of fattn.cu, included there once
#pragma once

// out[r][j] = j < col0 ? 0 : src[r][j - col0] for j < n_cols: a mask narrower than the K/V widened to n_cols columns
static __global__ void fattn_widen_mask(const char * __restrict__ src, const int64_t src_nb1, const int src_ne0,
        half * __restrict__ out, const int n_cols, const int col0) {
    const half * s = (const half *) (src + blockIdx.x * src_nb1);
    half       * o = out + (int64_t) blockIdx.x * n_cols;
    for (int j = threadIdx.x; j < n_cols; j += blockDim.x) {
        const int i = j - col0;
        o[j] = i < 0 ? __float2half(0.0f) : i < src_ne0 ? s[i] : __float2half(-INFINITY);
    }
}

void ggml_cuda_fattn_widen_mask(const ggml_tensor * mask, int64_t n_rows, half * out, int64_t n_cols, int64_t col0,
        cudaStream_t stream) {
    GGML_ASSERT(mask->type == GGML_TYPE_F16 && n_rows <= INT32_MAX && n_cols <= INT32_MAX);
    fattn_widen_mask<<<(unsigned) n_rows, 256, 0, stream>>>((const char *) mask->data, mask->nb[1], (int) mask->ne[0],
        out, (int) n_cols, (int) col0);
    CUDA_CHECK(cudaGetLastError());
}

// The stock kernels take a mask of every K/V column: a narrower one (ggml_flash_attn_ext_mask_col0) is widened into the
// end of dst's allocation, after the kernels' f16 copies of K/V: fattn_widened holds dst with that mask.
struct fattn_widened {
    ggml_tensor dst;
    ggml_tensor mask;
    size_t      size;

    fattn_widened(const ggml_tensor * fa) {
        const ggml_tensor * m = fa->src[3];
        dst  = *fa;
        mask = *m;
        mask.view_src = nullptr;
        mask.ne[0] = fa->src[1]->ne[1];
        mask.nb[1] = mask.ne[0]*sizeof(half);
        mask.nb[2] = mask.nb[1]*mask.ne[1];
        mask.nb[3] = mask.nb[2]*mask.ne[2];
        dst.src[3] = &mask;
        size = GGML_PAD(ggml_nbytes(&mask), 256);
    }
};
