# llama.cpp-kvstream-amd

KV streaming on AMD RDNA 4 cards with little memory: the KV cache lives in host RAM and the pages each step needs are
streamed to the card. This is a fork of [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
(release r630, `v20-9c6a37dab-r630`, of llama.cpp for AMD RDNA cards) with KV streaming on top. When a new release comes
out, our patches move onto it and `main` is replaced; the previous version stays available as a tag.

- Results and project page: <https://katalystnord.github.io/llama.cpp-kvstream/>
- The NVIDIA version: [llama.cpp-kvstream-nvidia](https://github.com/katalystnord/llama.cpp-kvstream-nvidia)
- Measured on 2026-12-25 on an RX 9070 16 GB: tag `v2-2026-12-25`. The version before it: tag `v1-2026-12-11`.

## Use

Switch it on with `--kv-stream`, and set the memory for resident pages with `--kv-resident-mib` (prompt reading) and
`--kv-resident-mib-decode` (writing). It needs Flash Attention set explicitly (`-fa on`), one sequence or a unified
cache, attention heads of size 256, and a q8_0 K cache with a q8_0 or q4_0 V cache, or q4_0 for both. The q8_0 K with
q4_0 V pair has to be named in the build, in `GGML_CUDA_FA_QUANTS`. `--kv-window N` is stew675's own long-context path;
the two cannot be combined.

An example, Qwen3.8 27B (3-bit) with a 256K window:

```bash
llama-server -m Qwen3.8-27B-IQ3_S.gguf -c 262144 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 512 \
  --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1200
```

A larger `--kv-resident-mib-decode` writes faster and takes more card memory. Leave room for the desktop if it runs on
the same card.

Options, off by default:

- `LLAMA_KV_STREAM_WAVE=24,4` streams through one small ring (4 slots of 24 pages) instead of two buffers that each hold
  everything a layer streams. The buffers grow with the context, the ring does not, so it suits very long contexts and
  small budgets. The result is the same attention. Only for models whose prompt reading attends the pages in place (6
  query heads per KV head, such as Qwen3.8). Tested with a 256K window and 240K tokens read.
- `LLAMA_KV_STREAM_SELECT=N` (approximate) reads all pages only once every `LLAMA_KV_STREAM_SELECT_EVERY` steps (default
  16) while writing. In between, each layer streams the N pages that got the most attention in the last full read. It
  writes faster and can miss things: in our tests on r604 it found 4 to 6 of 6 facts in a 60K text, where full reading
  found all 6.

`LLAMA_KV_STREAM_FREE_WAIT` is the longest wait, in ms, for the driver to hand freed card memory back when the server
changes between reading and writing (default 200, 0 turns it off). Without the wait the card can hold the old and the
new memory for a moment.

The pages of idle conversations do not stream.

## Branches

| Branch | What it adds | State |
|---|---|---|
| `main` | KV streaming, the small ring, page selection, idle pages | tested on an RX 9070 on this release with Qwen3.8 27B and Qwen3.6 35B-A3B; page selection and two conversations at once on r604 |
| `page-selection`, `idle-pages` | earlier steps of `main`, kept to read one change at a time | contained in `main` |
| `qwen4` | KV streaming for Qwen4 | not ready: it stalled in 3 of 3 runs on r604; it builds on this release |
| `quest` | decode reads a chosen part of the cache (Quest, approximate); not connected to KV streaming | no gain in our tests on r604; not built on this release yet |
| `bonsai-q2` | prompt reading for Q2_0 models through hipBLASLt, opt-in | no gain in our test on r604; not built on this release yet |

## Credits

stew675: the RDNA kernels and the release this builds on. Achyudh Ram ([@achyudh](https://github.com/achyudh)): KV
streaming on ROCm. Raymond Huang ([@RaymondHuang210129](https://github.com/RaymondHuang210129)): the original adaptive
KV streaming design, on CUDA. The ggml authors: llama.cpp. License: MIT.
