#pragma once

#include "ggml-rocmfp3-ple.h"

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_CUDA_Q3_PLE_INLINE static __host__ __device__ __forceinline__
#else
#define GGML_CUDA_Q3_PLE_INLINE static inline
#endif

enum ggml_cuda_q3_ple_get_rows_route {
    GGML_CUDA_Q3_PLE_GET_ROWS_NONE = 0,
    GGML_CUDA_Q3_PLE_GET_ROWS_QK32,
    GGML_CUDA_Q3_PLE_GET_ROWS_K160,
    GGML_CUDA_Q3_PLE_GET_ROWS_K160_RZ_S3,
};

GGML_CUDA_Q3_PLE_INLINE enum ggml_cuda_q3_ple_get_rows_route ggml_cuda_q3_ple_get_rows_route(
        enum ggml_type type, int64_t width) {
    if (type == GGML_TYPE_Q3_PLE_UE4M4_G16 && width > 0 && width % QK_Q3_PLE_UE4M4_G16 == 0) {
        return GGML_CUDA_Q3_PLE_GET_ROWS_QK32;
    }
    if (type == GGML_TYPE_Q3_PLE_K160_UE4M4 && width == QK_Q3_PLE_K160_UE4M4) {
        return GGML_CUDA_Q3_PLE_GET_ROWS_K160;
    }
    if (type == GGML_TYPE_Q3_PLE_K160_RZ_S3 && width == QK_Q3_PLE_K160_RZ_S3) return GGML_CUDA_Q3_PLE_GET_ROWS_K160_RZ_S3;
    return GGML_CUDA_Q3_PLE_GET_ROWS_NONE;
}

GGML_CUDA_Q3_PLE_INLINE float ggml_cuda_q3_ple_ue4m4_decode(uint8_t metadata) {
    const int exponent = metadata >> 4;
    const int mantissa = metadata & 15;
    return exponent == 0 ? ldexpf((float) mantissa, -11) : ldexpf((float) (16 + mantissa), exponent - 12);
}

GGML_CUDA_Q3_PLE_INLINE int ggml_cuda_q3_ple_code_value(uint8_t code) {
    switch (code & 7u) {
        case 1: return 1;
        case 2: return 2;
        case 3: return 4;
        case 5: return -1;
        case 6: return -2;
        case 7: return -4;
        default: return 0;
    }
}

template<int code_bytes>
GGML_CUDA_Q3_PLE_INLINE uint8_t ggml_cuda_q3_ple_code(const uint8_t * qs, int index) {
    const int bit = 3 * index;
    const int byte = bit >> 3;
    const int shift = bit & 7;
    uint16_t word = qs[byte];
    if (byte + 1 < code_bytes) {
        word |= (uint16_t) qs[byte + 1] << 8;
    }
    return (uint8_t) ((word >> shift) & 7u);
}

GGML_CUDA_Q3_PLE_INLINE float ggml_cuda_q3_ple_qk32_value(const uint8_t * row, int index) {
    const auto * block = (const block_q3_ple_ue4m4_g16 *) row + index / QK_Q3_PLE_UE4M4_G16;
    const int local = index % QK_Q3_PLE_UE4M4_G16;
    const float scale = ggml_cuda_q3_ple_ue4m4_decode(block->scales[local / 16]);
    return scale * ggml_cuda_q3_ple_code_value(ggml_cuda_q3_ple_code<12>(block->qs, local));
}

GGML_CUDA_Q3_PLE_INLINE float ggml_cuda_q3_ple_k160_value(const uint8_t * row, int index) {
    const auto * block = (const block_q3_ple_k160_ue4m4 *) row;
    const float scale = ggml_cuda_q3_ple_ue4m4_decode(block->scales[index / 16]);
    return scale * ggml_cuda_q3_ple_code_value(ggml_cuda_q3_ple_code<60>(block->qs, index));
}

GGML_CUDA_Q3_PLE_INLINE float ggml_cuda_q3_ple_ue4m3_decode(uint8_t raw) {
    if (raw >= 0x7f) {
        return 0.0f;
    }
    const int exponent = raw >> 3;
    const int mantissa = raw & 7;
    return exponent == 0 ? ldexpf((float) mantissa, -10) : ldexpf((float) (8 + mantissa), exponent - 11);
}

GGML_CUDA_Q3_PLE_INLINE int ggml_cuda_q3_ple_rz_s3_code_value(uint8_t mode, uint8_t code) {
    switch (code & 7u) {
        case 1: return 1;
        case 2: return 2;
        case 3: return 4;
        case 4: return mode ? -3 : 3;
        case 5: return -1;
        case 6: return -2;
        case 7: return -4;
        default: return 0;
    }
}

GGML_CUDA_Q3_PLE_INLINE float ggml_cuda_q3_ple_k160_rz_s3_value(const uint8_t * row, int index) {
    const auto * block = (const block_q3_ple_k160_rz_s3 *) row;
    const uint8_t metadata = block->scales[index / 16];
    const float scale = ggml_cuda_q3_ple_ue4m3_decode(metadata & 0x7f);
    const int level = ggml_cuda_q3_ple_rz_s3_code_value(metadata >> 7, ggml_cuda_q3_ple_code<60>(block->qs, index));
    return scale * level;
}

#undef GGML_CUDA_Q3_PLE_INLINE
