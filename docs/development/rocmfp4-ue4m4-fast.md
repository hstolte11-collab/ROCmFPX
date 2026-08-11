# ROCmFP4 UE4M4 FAST

This fork carries a distinct ROCmFP4 Codebook10 format with one unsigned E4M4
scale per 32 weights. It is intentionally a new GGUF tensor type; it must not
alias the existing single-UE4M3 `Q4_0_ROCMFP4_FAST` wire.

## Wire identity

| Item | Value |
|---|---:|
| GGML tensor type | `GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST = 108` |
| GGML type count | `109` |
| Logical block size | 32 weights |
| Serialized block size | 17 bytes |
| Payload | 16 packed Codebook10 nibbles |
| Metadata | one unsigned E4M4 byte at offset 16 |

Byte `i` stores code `i` in its low nibble and code `i + 16` in its high
nibble. The codebook is:

```text
{ 0, 1, 2, 3, 4, 6, 8, 10,
  0,-1,-2,-3,-4,-6,-8,-10 }
```

The fork-local public ID 108 is not the private Phase-F1 ID 46. The block bytes
and scalar quantization contract are nevertheless preserved exactly.

## UE4M4 scale

For metadata byte `m`:

```text
exponent = m >> 4
mantissa = m & 15
scale = mantissa * 2^-11                  if exponent == 0
scale = (16 + mantissa) * 2^(exponent-12) otherwise
```

All 256 metadata values are legal. Reconstruction is FP32
`scale * Codebook10[nibble]`.

Reference quantization searches metadata in ascending order, chooses the
nearest code for each weight, minimizes SSE over the 32-weight block, and uses
strict `<` tie ordering so the first candidate wins. Weighted quantization uses
the same search with the fork's importance-matrix weights.

## File types and recipes

| File type | ID | Policy |
|---|---:|---|
| `Q4_0_ROCMFP4_UE4M4_FAST` | 120 | eligible weights use UE4M4 FAST |
| `Q4_0_ROCMFP4_UE4M4_STRIX` (`..._STRIX_FAST` CLI alias) | 121 | UE4M4-only weights; token embeddings Q6_K |
| `Q4_0_ROCMFP4_UE4M4_STRIX_LEAN` | 122 | UE4M4-only weights; token embeddings Q5_K |

The two Strix recipes use UE4M4 FAST for ordinary transformer weights,
attention K/V weights, and `output.weight`. They do not emit the old UE4M3
ROCmFP4 tensor types. Existing MTP-sensitive projection protection remains in
force and may promote those small tensors to Q8_0.

## Backend coverage

| Path | Status |
|---|---|
| CPU reference quantize/dequantize | implemented |
| CPU Q8_0 vec-dot, scalar + AVX2 | implemented |
| ROCm/CUDA generic dequantization | implemented |
| ROCm/CUDA GET_ROWS | implemented |
| ROCm/CUDA MMVQ decode | implemented |
| ROCm/CUDA MMQ prefill | implemented |
| ROCm/CUDA routed `MUL_MAT_ID` | implemented |
| CUDA 13.2 sm_120 | compile-qualified; runtime remains unclaimed |
| CPY / SET_ROWS | not advertised for the new type |
| FlashAttention KV-cache | not registered; this is a weight type |
| Vulkan | not registered |

## Qualification

The checked-in wire test vendors the 10 UE4M4 FAST cases from the sealed
Phase-F1 60-case corpus and also checks every metadata value:

```bash
cmake --build build-cpu-ue4m4 --target test-rocmfp4-ue4m4-wire test-quantize-fns
build-cpu-ue4m4/bin/test-rocmfp4-ue4m4-wire
build-cpu-ue4m4/bin/test-quantize-fns
```

ROCm/gfx1151 backend checks:

```bash
export HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$PWD/build-rocm-ue4m4/bin:/opt/rocm/core-7.14/lib:/opt/rocm/core-7.14/lib/llvm/lib"
build-rocm-ue4m4/bin/test-backend-ops test -b ROCm0 -o MUL_MAT    -p 'q4_0_rocmfp4_ue4m4_fast.*type_b=f32'
build-rocm-ue4m4/bin/test-backend-ops test -b ROCm0 -o MUL_MAT_ID -p 'q4_0_rocmfp4_ue4m4_fast'
build-rocm-ue4m4/bin/test-backend-ops test -b ROCm0 -o GET_ROWS   -p 'q4_0_rocmfp4_ue4m4_fast'
```

Current qualification counts are 10/10 sealed wire cases, 256/256 metadata
values, 41/41 dense ROCm cases, 73/73 routed ROCm cases, and 4/4 ROCm GET_ROWS
cases. ROCm model serving must still use `--no-mmap` on Strix Halo.

Source provenance: Phase-F1 base commit
`221f0f6356efe2260023208365705ec5d5a7c8f5`; sealed corpus SHA-256
`d2751d9f87a0ea94a4c70257d31811d86c15ca785ec05b47aede075a3758c901`.
