# llama.cpp-kvstream-amd

KV streaming on AMD RDNA 4 cards with little memory: the KV cache lives in host RAM and the pages each step needs are
streamed to the card. This is a fork of [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
(his release r598 of llama.cpp for AMD RDNA cards) with KV streaming on top.

- Results and project page: <https://katalystnord.github.io/llama.cpp-kvstream/>
- The NVIDIA version: [llama.cpp-kvstream-nvidia](https://github.com/katalystnord/llama.cpp-kvstream-nvidia)
- The version those results were measured on: tag `v1-2026-12-11`. The code on `main` has not been benchmarked yet.

## Use

Switch it on with `--kv-stream`, and set the memory for resident pages with `--kv-resident-mib` (prompt reading) and
`--kv-resident-mib-decode` (writing). It needs Flash Attention set explicitly (`-fa on`), one sequence or a unified
cache, attention heads of size 256, and a q8_0 K cache with a q8_0 or q4_0 V cache, or q4_0 for both. `--kv-window N` is
stew675's own long-context path; the two cannot be combined.

## Credits

stew675: the RDNA kernels and the release this builds on. Achyudh Ram ([@achyudh](https://github.com/achyudh)): KV
streaming on ROCm. Raymond Huang ([@RaymondHuang210129](https://github.com/RaymondHuang210129)): the original adaptive
KV streaming design, on CUDA. The ggml authors: llama.cpp. License: MIT.
