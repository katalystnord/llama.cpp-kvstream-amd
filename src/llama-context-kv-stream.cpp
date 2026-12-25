// kv-stream (--kv-stream): the members of llama_context that serve KV streaming, and its trade of compute memory for
// resident pages between prefill and decode. llama-context.cpp only calls in here.
#include "llama-context.h"

#include "llama-impl.h"
#include "llama-kv-stream.h"
#include "llama-memory.h"
#include "llama-model.h"

#include <algorithm>
#include <stdexcept>

void llama_context::kv_stream_init_params(const llama_context_params & params) {
    cparams.kv_resident_size = params.kv_resident_size;
    cparams.kv_resident_size_decode = params.kv_resident_size_decode;
    cparams.n_tokens_decode         = std::min(params.n_tokens_decode > 0 ? params.n_tokens_decode : 4u, cparams.n_ubatch);

    if (cparams.kv_resident_size > 0 && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        throw std::runtime_error("KV streaming requires Flash Attention to be enabled explicitly");
    }

    // KV streaming attends through page tables (ggml_flash_attn_ext_set_kv_stream), which do not combine with kv_rows
    if (cparams.kv_resident_size > 0) {
        cparams.auto_fkvr = false;
    }

    // KV streaming and this tree's other KV placements are alternatives: the resident window (--kv-window) and the
    // attendance pool (--kv-attendance-pool) place the same cache another way.
    if (cparams.kv_resident_size > 0 && (cparams.kv_resident_cells != 0 || cparams.kv_region_pool != 0)) {
        throw std::runtime_error("KV streaming (--kv-stream) cannot be combined with --kv-window or --kv-attendance-pool");
    }

    // KV streaming: the paged kernels read the derived kq mask (prefill-shaped batches, as everywhere) and the packed
    // one (decode, and the GPU part of split attention, whose mask is a narrowed view); the packed mask is reserved.
    if (cparams.kv_resident_size > 0) {
        cparams.kq_mask_packed_reserve = 1;
    }
}

void llama_context::kv_stream_attach(const llama_context_params & params) {
    // KV streaming: page moves are queued on the stream of the backend that computes the graphs
    if (llama_kv_stream * kv_stream = memory ? memory->get_kv_stream() : nullptr) {
        for (auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == kv_stream->device()) {
                kv_stream->set_backend(backend.get(), model.hparams.n_head());
                kv_stream->check_budget(cparams.n_ubatch, cparams.kv_resident_size_decode);
            }
        }
        if (cparams.kv_resident_size_decode > 0 && cparams.kv_resident_size_decode < cparams.kv_resident_size) {
            LLAMA_LOG_WARN("%s: the decode KV budget (%zu MiB) is smaller than the prefill budget (%zu MiB): decode has "
                    "the smaller compute buffers, so this only keeps fewer pages resident between prefills\n", __func__,
                    cparams.kv_resident_size_decode/(1024*1024), cparams.kv_resident_size/(1024*1024));
        }
    } else if (cparams.kv_resident_size > 0 && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        throw std::runtime_error("KV streaming is not supported by this model's memory");
    }

    if (cparams.kv_resident_size_decode > 0 && params.ctx_other) {
        phase_leader = params.ctx_other;
        phase_leader->phase_followers.push_back(this);
    }
}

void llama_context::kv_stream_cancel() {
    if (llama_kv_stream * kv_stream = memory ? memory->get_kv_stream() : nullptr) {
        synchronize();
        kv_stream->cancel();
    }
}

bool llama_context::switch_phase(bool decode, uint32_t n_tokens_next) {
    if (decode == phase_decode) {
        return true;
    }
    synchronize();
    const bool streams = memory && memory->get_kv_stream();
    if (decode) {
        // the followers' compute buffers shrink first, then ours, then the pool grows into what they freed
        for (llama_context * f : phase_followers) {
            f->switch_phase(true, n_tokens_next);
        }
    } else if (streams) {
        // the pool shrinks before the prefill buffers come back (a follower grows its own on its next prefill)
        if (!memory->resize_kv_stream(cparams.kv_resident_size, false)) {
            // without a pool the graphs cannot be reserved: the batch that retries the pool reserves them
            phase_decode       = decode;
            sched_need_reserve = true;
            return false;
        }
    }
    phase_decode       = decode;
    sched_need_reserve = true;
    if (decode && !model.no_alloc()) {
        // the compute buffers only grow (ggml_gallocr_reserve_n) and the scheduler is reused (sched_new), so the decode
        // reserve alone keeps the prefill-sized buffers: release them so the decode reserve sizes them down and the
        // pool grows into what they held
        // (a draft context has no stream of its own: wait on the device that holds the largest buffers)
        ggml_backend_dev_t dev     = nullptr;
        size_t             n_freed = 0;
        for (auto & backend : backends) {
            ggml_backend_dev_t dev_cur = ggml_backend_get_device(backend.get());
            const size_t       size    = sched ? ggml_backend_sched_get_buffer_size(sched.get(), backend.get()) : 0;
            if (ggml_backend_dev_type(dev_cur) != GGML_BACKEND_DEVICE_TYPE_CPU && size > n_freed) {
                dev     = dev_cur;
                n_freed = size;
            }
        }
        const size_t free_before = dev ? llama_kv_stream_dev_free(dev) : 0;
        drop_compute_buffers();
        if (dev) {
            llama_kv_stream_wait_freed(dev, free_before, n_freed);
        }
    }
    sched_reserve(true);
    if (decode && streams) {
        return memory->resize_kv_stream(cparams.kv_resident_size_decode, true, n_tokens_next);
    }
    return true;
}

bool llama_context::kv_stream_prepare_batch(uint32_t n_tokens_all) {
    // kv_resident_size_decode: decode batches run with decode-sized compute buffers and a larger KV stream pool. The
    // memory is traded in the order that never needs both: the pool shrinks before the prefill buffers come back, and
    // grows after the compute buffers shrank.
    // The first switch waits for a prefill (or a restored state): small batches before one (a warmup) may run before a
    // draft context has allocated its buffers, which the decode pool would take.
    if (cparams.kv_resident_size_decode > 0) {
        const bool decode_batch = n_tokens_all <= cparams.n_tokens_decode;
        phase_seen_prefill = phase_seen_prefill || !decode_batch;
        const llama_kv_stream * kv_stream = memory->get_kv_stream();
        bool has_pool = true;
        if (decode_batch != phase_decode && phase_seen_prefill) {
            has_pool = switch_phase(decode_batch, n_tokens_all);
        } else if ((kv_stream && !kv_stream->has_pool()) || (phase_decode && memory->kv_stream_needs_resize(n_tokens_all))) {
            // a pool that could not be allocated earlier, or a context that outgrew the decode slots (split the same
            // budget again): allocate the phase's pool, and rebuild the graphs, whose views point into the old one
            synchronize();
            has_pool = phase_decode ? memory->resize_kv_stream(cparams.kv_resident_size_decode, true, n_tokens_all)
                                    : memory->resize_kv_stream(cparams.kv_resident_size, false);
            for (auto & res : gf_res_prev) {
                if (res) {
                    res->reset();
                }
            }
            gf_res_prev_active = nullptr;
        }
        return has_pool;
    }
    return true;
}
