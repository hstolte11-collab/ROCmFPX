# Credits - Qwen 3.8 Next Flash ROCMFPX MUTANT RAZERFAST

This runtime and model package stand on a lot of other people's work. The
list below is the set of contributions we can actually trace.

## Model

- **Qwen team (Alibaba)** - Qwen3.8-Flash-Next: architecture, weights,
  tokenizer, and the Qwen Community License 1.0 that the published GGUFs are
  distributed under. https://huggingface.co/Qwen/Qwen3.8-Flash-Next

## Runtime base

- **ggml / llama.cpp authors and contributors** - upstream release `b10752`
  (`b96806d96061049a5b574269b049bf6241d63d46`) is the entire base of this
  branch. MIT, Copyright (c) 2023-2026 The ggml authors.
  https://github.com/ggml-org/llama.cpp

Upstream commits that this runtime depends on for Qwen3.8-Flash-Next
correctness, all landed in `b10752`:

| PR | Commit | Author (git) | What it fixed |
|---|---|---|---|
| #27941 | `36b10154383b` | Daniel Han | Qwen4Exp correctness bundle: indexer cache seq-copy, block keying, PLE validation, tensor-split guard |
| #28123 | `0eadefebd3f8` | Pascal | Qwen4Exp native recurrent rollback for MTP |
| #27466 | `f8dbcd618937` | Jaden_Mach | HIP radix TOP_K for rows wider than 1024 (removes the >1K QSA decode cliff on gfx1151) |
| #28040 | `b356fa262464` | Pascal | O(log n) PLE predecessor lookup |
| #27991 | `2d8d612e4c68` | itsnotoger | non-contiguous KV state restore (speeds up the RAM/disk prompt-cache restore path) |
| #28023 | `09412af38a9f` | Pascal | QSA indexer-head summation without transpose/copy chains |
| #28159, #28173 | `9d817213a097`, `d11b3cc7ed2b` | Sigbjorn Skjaeret | NextN loader: load `n_layer_nextn` early and size trailing NextN blocks with `n_layer_all` |

Earlier Qwen4Exp and MTP groundwork that these builds on: Daniel Han
(`qwen4exp` support, #27742), JJJYmmm (MTP graph, #27739), Ryan Monsurate
(NextN/MTP draft head and `--mtp` converter path, #27836).

## ROCmFPX lineage

- **Charlie (`charlie12345`) - ROCmFPX** - the FP4/FPx quant family for AMD
  that this fork descends from, including the original `Q4_0_ROCMFP4` FAST
  layout (Codebook10 nibbles, 17-byte blocks, UE4M3 scale) that `Q4_RZ5_FAST`
  and `Q4_UE4M4_FAST` extend. https://github.com/charlie12345/ROCmFPX
- **CIRU (`ciru-ai`)** - the ROCmFP3 3-bit code family, the UE4M3 scale
  decode and pack/unpack that our `Q3_PLE_*` K160 rows keep byte-compatible
  with at the code level, and the Q4_1-to-IU4 gfx1151 kernels, PLE paging, and
  H121 persistent MTP-input fix that we studied while building the disk PLE
  path. https://github.com/ciru-ai/ROCmFPX and
  https://github.com/ciru-ai/Qwen3.8-Flash-CIRU-STRIX-IU4
- **AgentionAI / Laurent Zuijdwijk** - the first public ROCmFP4 FAST
  Qwen3.8-Flash-Next GGUF plus matched MTP draft head, whose artifact contract
  (external MTP sidecar, dense draft attention) our package follows.
  https://huggingface.co/agentionai/Qwen3.8-Flash-Next-ROCmFP4-FAST-GGUF

## This branch

The `Q4_RZ5_FAST`, `Q4_UE4M4_FAST`, and `Q3_PLE_K160_RZ_S3` codecs, their
HIP/CPU kernels, the on-disk PLE pager, the persistent server prompt cache,
the role-aware quantization recipe, and the calibration screens that selected
it were developed on an AMD Strix Halo (Ryzen AI MAX+ 395 / Radeon 8060S)
system by the repository owner with AI assistance. Every line was built,
tested, and reviewed on that hardware before publication.
