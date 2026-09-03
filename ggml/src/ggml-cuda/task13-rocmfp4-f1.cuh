#pragma once

#include "../ggml-rocmfp4-v2-f1.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

using block_q4_rz5_fast = ggml_rocmfp4_v2_f1_fast_block;
using block_q4_ue4m4_fast = ggml_rocmfp4_v2_f1_fast_block;

static constexpr int QK_Q4_RZ5_FAST = GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
static constexpr int QR_Q4_RZ5_FAST = 2;
static constexpr int QI_Q4_RZ5_FAST = QK_Q4_RZ5_FAST / (4 * QR_Q4_RZ5_FAST);
static constexpr int QK_Q4_UE4M4_FAST = GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
static constexpr int QR_Q4_UE4M4_FAST = 2;
static constexpr int QI_Q4_UE4M4_FAST = QK_Q4_UE4M4_FAST / (4 * QR_Q4_UE4M4_FAST);

static_assert(sizeof(block_q4_rz5_fast) == 17, "bad RZ5 block size");
static_assert(sizeof(block_q4_ue4m4_fast) == 17, "bad UE4M4 block size");
static_assert(offsetof(block_q4_rz5_fast, metadata) == 16, "bad RZ5 metadata offset");
static_assert(offsetof(block_q4_ue4m4_fast, metadata) == 16, "bad UE4M4 metadata offset");

static __device__ __forceinline__ float task13_u32_as_f32(uint32_t bits) {
#if defined(GGML_USE_HIP)
    return __uint_as_float(bits);
#else
    return __uint_as_float(bits);
#endif
}

static __device__ __forceinline__ float task13_ue4m3_to_f32(uint8_t raw) {
    raw &= 0x7f;
    const int exp = raw >> 3;
    const int man = raw & 7;
    if (exp == 0) {
        return (float) man * (1.0f / 1024.0f);
    }
    return task13_u32_as_f32(((uint32_t) exp + 119u) << 23 | ((uint32_t) man << 20));
}

static __device__ __forceinline__ float task13_ue4m4_to_f32(uint8_t raw) {
    const int exp = raw >> 4;
    const int man = raw & 15;
    if (exp == 0) {
        return (float) man * (1.0f / 2048.0f);
    }
    return task13_u32_as_f32(((uint32_t) exp + 119u) << 23 | ((uint32_t) man << 19));
}

static __host__ __device__ __forceinline__ int8_t task13_c10_value(uint8_t code) {
    constexpr int8_t values[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
    return values[code & 15];
}

static __host__ __device__ __forceinline__ int8_t task13_rz5_value(uint8_t code, bool negative_mode) {
    code &= 15;
    if (code == 8) {
        return negative_mode ? -5 : 5;
    }
    return task13_c10_value(code);
}

static __device__ __forceinline__ int task13_get_qs_i32(const uint8_t * codes, int i32) {
    int value;
    memcpy(&value, codes + 4 * i32, sizeof(value));
    return value;
}

static __device__ __forceinline__ int2 task13_expand_nibbles_i8(int packed, bool rz5, bool negative_mode) {
    uint32_t low = 0;
    uint32_t high = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t byte = ((uint32_t) packed >> (8 * i)) & 0xff;
        const int8_t lo = rz5 ? task13_rz5_value(byte, negative_mode) : task13_c10_value(byte);
        const int8_t hi = rz5 ? task13_rz5_value(byte >> 4, negative_mode) : task13_c10_value(byte >> 4);
        low |= (uint32_t) (uint8_t) lo << (8 * i);
        high |= (uint32_t) (uint8_t) hi << (8 * i);
    }
    return make_int2((int) low, (int) high);
}
