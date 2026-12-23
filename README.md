# llama.cpp-kvstream-amd

KV streaming on AMD RDNA 4 cards with little memory: the KV cache lives in host RAM and the pages each step needs are
streamed to the card. This is a fork of [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
(his release r604 of llama.cpp for AMD RDNA cards) with KV streaming on top. When he releases, our patches move onto the
new release and `main` is replaced; the previous version stays available as a tag.

- Results and project page: <https://katalystnord.github.io/llama.cpp-kvstream/>
- The NVIDIA version: [llama.cpp-kvstream-nvidia](https://github.com/katalystnord/llama.cpp-kvstream-nvidia)
- The version those results were measured on: tag `v1-2026-12-11`. The newer code has not been benchmarked yet.

## Use

Switch it on with `--kv-stream`, and set the memory for resident pages with `--kv-resident-mib` (prompt reading) and
`--kv-resident-mib-decode` (writing). It needs Flash Attention set explicitly (`-fa on`), one sequence or a unified
cache, attention heads of size 256, and a q8_0 K cache with a q8_0 or q4_0 V cache, or q4_0 for both. `--kv-window N` is
stew675's own long-context path; the two cannot be combined.

Experimental: `LLAMA_KV_STREAM_SELECT=N` reads all pages only once every `LLAMA_KV_STREAM_SELECT_EVERY` steps (default
16) while writing. In between, each layer streams the N pages that got the most attention in the last full read. This
copies less, but it is approximate: a page that becomes important is missed until the next full read. Off by default,
and not tested on a GPU yet.

Experimental: `LLAMA_KV_STREAM_WAVE=24,4` streams through one small ring (4 slots of 24 pages) instead of two buffers
that each hold everything a layer streams. The buffers grow with the context, the ring does not, so more pages stay
resident at the same `--kv-resident-mib-decode`, and a small budget works at any context. The result is the same
attention. Only for models whose prompt reading attends the pages in place (6 query heads per KV head, such as
Qwen3.8). Off by default, and not tested on a GPU yet.

## Branches

| Branch | What it adds | State |
|---|---|---|
| `main` | KV streaming | see the README there |
| `idle-pages` (this one) | `page-selection`, and the pages of idle conversations are not streamed | page logic tested without a GPU; not run on a GPU yet |
| `page-selection` | KV streaming on r604, and reading only the pages that matter between full reads (approximate, off by default) | page logic tested without a GPU; not run on a GPU yet |
| `qwen4` | KV streaming for Qwen4 | builds; not tested on this release |
| `quest` | decode reads a chosen part of the cache (Quest, approximate); not connected to KV streaming yet | builds; not tested on this release |
| `bonsai-q2` | faster prompt reading for Q2_0 models through hipBLASLt, opt-in | builds; not tested on this release |

## Credits

stew675: the RDNA kernels and the release this builds on. Achyudh Ram ([@achyudh](https://github.com/achyudh)): KV
streaming on ROCm. Raymond Huang ([@RaymondHuang210129](https://github.com/RaymondHuang210129)): the original adaptive
KV streaming design, on CUDA. The ggml authors: llama.cpp. License: MIT.
