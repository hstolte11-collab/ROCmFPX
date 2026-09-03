# Qwen 3.8 Next Flash ROCMFPX MUTANT RAZERFAST - runtime

This branch is the exact `llama.cpp` runtime that loads and serves the
**Qwen 3.8 Next Flash ROCMFPX MUTANT RAZERFAST** GGUF package on AMD Strix Halo
(`gfx1151`, Radeon 8060S). It is upstream `llama.cpp` release `b10752`
(`b96806d96061049a5b574269b049bf6241d63d46`) plus one overlay of 68 paths.

Stock `llama.cpp` does **not** load these GGUFs. The package uses three GGML
tensor types that exist only in this branch.

Model files, model card, and evaluation notes:
https://huggingface.co/hstolte/Qwen3.8-Next-Flash-ROCmFPX-MUTANT-RAZERFAST-GGUF

## What the overlay adds

| Area | Change |
|---|---|
| New GGML types | `Q4_RZ5_FAST` (id 69), `Q4_UE4M4_FAST` (id 71), `Q3_PLE_K160_RZ_S3` (id 111); reserved `Q3_PLE_UE4M4_G16` (109), `Q3_PLE_K160_UE4M4` (110) |
| Body codec | `ggml/src/ggml-rocmfp4-v2-f1.{c,h}`: 17-byte / 32-weight FAST blocks, CPU reference quant/dequant, checked serializers |
| PLE codec | `ggml/src/ggml-rocmfp3-ple.c`, `ggml/include/ggml-rocmfp3-ple.h`: 70-byte / 160-value K160 rows for `per_layer_token_embd.weight` |
| HIP / CUDA kernels | dequant, `GET_ROWS`, `MMVQ`, `MMQ` tile loaders, and routed `MUL_MAT_ID` for types 69 and 71; K160 `GET_ROWS` for type 111 (`ggml/src/ggml-cuda/*`) |
| CPU kernels | vec-dot and `GET_ROWS` for the new types (`ggml/src/ggml-cpu/*`) |
| Qwen4Exp model | role-aware external MTP draft sidecar, persistent MTP continuation inputs, PLE validation, optional QSA draft attention (`src/models/qwen4exp.cpp`) |
| Disk PLE | `src/llama-ple-disk.{cpp,h}`: keep the 22.4 GB PLE table on NVMe and `pread` only gathered rows, optionally with `O_DIRECT` |
| Server prompt cache | `tools/server/server-cache-disk*.h`, `server-context.cpp`: persistent on-disk prompt/KV cache with target + draft + speculative state, fail-closed restore |
| Quantizer | `src/llama-quant.cpp`: regex tensor-type overrides so a recipe can place types per tensor role |
| Converter | `conversion/qwen4exp.py`, `convert_hf_to_gguf.py`: MTP export for Qwen4Exp |
| Tests | `tests/test-task12-private-producer.cpp`, `test-rocmfp3-ple-wire.cpp`, `test-speculative-mtp-state.cpp`, `test-cache-disk-io.cpp`, `test-cache-disk-checkpoint-plan.cpp`, `test-server-prompt-data.cpp`, `tools/server/tests/unit/test_cache_disk.py`, extended `test-gguf`, `test-backend-ops`, `test-arg-parser`, `gguf-py/tests/test_quants.py` |

## Build (ROCm, gfx1151)

The package was qualified with ROCm 10.0 (`/opt/rocm/core-10.0`, HIP 7.15,
LLVM from the same tree). ROCm 7.14 host builds were not accepted for the
final artifacts.

```sh
git clone --branch mutant-razerfast-b10752 https://github.com/hstolte11-collab/ROCmFPX.git
cd ROCmFPX

export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
export HIP_DEVICE_LIB_PATH=/opt/rocm/amdgcn/bitcode

cmake -S . -B build-rocm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1151 \
  -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF
cmake --build build-rocm -j
```

CPU-only build for tests and tooling:

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-cpu -j
```

## Run

Environment used for every qualified run on Strix Halo:

```sh
export LD_LIBRARY_PATH=$PWD/build-rocm/bin:/opt/rocm/lib:/opt/rocm/lib/llvm/lib
export HSA_ENABLE_SDMA=0
unset HSA_OVERRIDE_GFX_VERSION
```

Target only, PLE resident in shared memory (needs roughly 90 GB + KV):

```sh
build-rocm/bin/llama-server \
  -m Qwen3.8-Next-Flash-ROCmFPX-MUTANT-RAZERFAST.gguf \
  -c 8192 -b 512 -ub 512 -ngl 999 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --kv-unified --cont-batching \
  --ctx-checkpoints 4 --checkpoint-min-step 2048 \
  --jinja --no-mmap --metrics --host 127.0.0.1 --port 8080
```

Target + MTP draft sidecar (speculative decoding):

```sh
build-rocm/bin/llama-server \
  -m Qwen3.8-Next-Flash-ROCmFPX-MUTANT-RAZERFAST.gguf \
  --spec-draft-model Qwen3.8-Next-Flash-ROCmFPX-MUTANT-RAZERFAST-MTP.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.0 \
  -c 8192 -b 512 -ub 512 -ngl 999 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --kv-unified --cont-batching \
  --ctx-checkpoints 4 --checkpoint-min-step 2048 \
  --jinja --no-mmap --metrics --host 127.0.0.1 --port 8080
```

PLE on disk with `O_DIRECT` (drops resident need to roughly 70 GB):

```sh
  --ngram-on-disk --ngram-io-threads 64 --ngram-cache 256 --ngram-direct-io
```

Always pass `--no-mmap` on ROCm shared-memory systems.

## Flags added by this branch

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--ngram-on-disk` | `LLAMA_ARG_NGRAM_ON_DISK` | off | keep `per_layer_token_embd.weight` on disk and `pread` only gathered rows |
| `-mp, --model-ple FNAME` | `LLAMA_ARG_MODEL_PLE` | unset | read the PLE tensor from a separate GGUF; implies `--ngram-on-disk` |
| `--ngram-io-threads N` | `LLAMA_ARG_NGRAM_IO_THREADS` | 64 | parallel `pread` workers for the on-disk PLE |
| `--ngram-cache MiB` | `LLAMA_ARG_NGRAM_CACHE` | 256 | raw-row cache for the on-disk PLE; 0 disables |
| `--ngram-direct-io` / `--no-ngram-direct-io` | `LLAMA_ARG_NGRAM_DIRECT_IO` | on | read PLE rows with `O_DIRECT` |
| `--cache-disk PATH` | `LLAMA_ARG_CACHE_DISK` | disabled | directory for the persistent prompt/KV cache (server) |
| `--cache-disk-max N` | `LLAMA_ARG_CACHE_DISK_MAX` | 32768 MiB | persistent cache size cap; 0 = unlimited |
| `--cache-disk-block N` | `LLAMA_ARG_CACHE_DISK_BLOCK` | 256 | token block size for persistent cache lookup |

Environment toggles:

| Variable | Meaning |
|---|---|
| `LLAMA_QWEN4EXP_MTP_QSA=1` | run the MTP draft head with Qwen Sparse Attention instead of the default dense attention (experimental A/B route, not the qualified default) |
| `GGML_CUDA_RZ5_MMID_BF16_BLAS=1` | route RZ5 routed-expert `MUL_MAT_ID` through a BF16 BLAS path instead of the native MMQ/MMVQ kernels (experiment only) |

Upstream flags that matter for this model: `--cache-ram N`, `--cache-idle-slots` /
`--no-cache-idle-slots`, `--ctx-checkpoints`, `--checkpoint-min-step`,
`--spec-type draft-mtp`, `--spec-draft-n-max`, `--spec-draft-p-min`.

### Prompt cache modes that were exercised

| Mode | Flags |
|---|---|
| C-OFF | `--cache-ram 0 --no-cache-idle-slots` |
| C-RAM | `--cache-ram <MiB> --cache-idle-slots` |
| C-DISK | `--cache-ram 0 --no-cache-idle-slots --cache-disk <dir> --cache-disk-max <MiB> --cache-disk-block <N>` |
| C-HYB | `--cache-ram <MiB> --cache-idle-slots --cache-disk <dir> --cache-disk-max <MiB> --cache-disk-block <N>` |

## Quantize your own

`llama-quantize` in this branch accepts regex tensor-type overrides so the
private types can be placed per tensor role. The published package used
`Q4_RZ5_FAST` for 770 body matrices, `Q4_UE4M4_FAST` for the 36
`blk.*.ssm_beta.weight` tensors and two output hyper-connection matrices,
`Q3_PLE_K160_RZ_S3` for `per_layer_token_embd.weight`, `Q8_0` for token
embeddings, output, and QSA indexer projections, and left norms, gates,
biases, and SSM controls in F32. Type names accepted by the CLI are
`q4_rz5_fast`, `q4_ue4m4_fast`, and `q3_ple_k160_rz_s3`.

## Tests

Run on the exact bytes of this branch with a CPU build before publication
(GNU 13.3.0, x86-64):

```text
test-task12-private-producer      PASS
test-rocmfp3-ple-wire             PASS
test-speculative-mtp-state        PASS
test-cache-disk-io                PASS
test-cache-disk-checkpoint-plan   PASS
test-server-prompt-data           PASS
test-gguf                         PASS
test-arg-parser                   PASS
gguf-py/tests/test_quants.py      2 passed
tools/server/tests/unit/test_cache_disk.py + test_kv_keep_only_active (2)  12 passed
```

ROCm 10 / gfx1151 builds of the same overlay (built inside a pinned
container without `/dev/kfd`) passed the focused HIP tests, the synthetic
recurrent rollback test, and the save/load state test over 110 test model
architectures with a multi-sequence replay max diff of 0.

## What is not claimed

- No perplexity, benchmark, or task-quality number has been measured for the
  published model. The quantization claims on the model card are
  calibration-set reconstruction metrics, not model quality.
- No sustained throughput benchmark was run. Numbers on the model card are
  single-request acceptance smokes.
- No dense-vs-QSA A/B, no batch geometry sweep, no long-context qualification.
- CPU and Vulkan back ends have the reference codec but no tuned kernels;
  they were not used for any model run.

## Credits

See [MUTANT-RAZERFAST-CREDITS.md](MUTANT-RAZERFAST-CREDITS.md).

## License

MIT, same as upstream `llama.cpp`. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) on the `ue4m4-fast` branch.
Model weights are separately licensed under the Qwen Community License 1.0 in
the Hugging Face repository.
