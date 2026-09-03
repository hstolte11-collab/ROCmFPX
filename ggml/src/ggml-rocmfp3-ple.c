#include "ggml-rocmfp3-ple.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// Index order is the 3-bit wire code.
static const int8_t fp3_codebook[8] = { 0, 1, 2, 4, 0, -1, -2, -4 };
static const int8_t rz_s3_codebooks[2][8] = {
    { 0, 1, 2, 4,  3, -1, -2, -4 },
    { 0, 1, 2, 4, -3, -1, -2, -4 },
};

static float f32_add(float a, float b) {
    volatile float value = a + b;
    return value;
}

static float f32_sub(float a, float b) {
    volatile float value = a - b;
    return value;
}

static float f32_mul(float a, float b) {
    volatile float value = a * b;
    return value;
}

static float f32_div(float a, float b) {
    volatile float value = a / b;
    return value;
}

bool ggml_rocmfp3_ple_validate_row_width(enum ggml_type type, int64_t width) {
    if (type == GGML_TYPE_Q3_PLE_UE4M4_G16) {
        return width > 0 && width % QK_Q3_PLE_UE4M4_G16 == 0;
    }
    if (type == GGML_TYPE_Q3_PLE_K160_UE4M4 || type == GGML_TYPE_Q3_PLE_K160_RZ_S3) {
        return width == 160;
    }
    return false;
}

float ggml_rocmfp3_ple_ue4m4_decode(uint8_t metadata) {
    const int exponent = metadata >> 4;
    const int mantissa = metadata & 15;
    return exponent == 0 ? ldexpf((float) mantissa, -11) : ldexpf((float) (16 + mantissa), exponent - 12);
}

int ggml_rocmfp3_ple_ue4m3_decode(uint8_t raw, float * value) {
    if (value == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (raw >= 0x7f) {
        return GGML_ROCMFP3_PLE_INVALID_CODE;
    }
    const int exponent = raw >> 3;
    const int mantissa = raw & 7;
    *value = exponent == 0 ? ldexpf((float) mantissa, -10) : ldexpf((float) (8 + mantissa), exponent - 11);
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_code_payload_size(size_t code_count, size_t * payload_size) {
    if (payload_size == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (code_count == 0 || code_count % 8 != 0) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const size_t group_count = code_count / 8;
    if (group_count > SIZE_MAX / 3) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    *payload_size = group_count * 3;
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_pack_codes3(
        const uint8_t * codes, size_t code_count,
              uint8_t * payload, size_t payload_size) {
    if (codes == NULL || payload == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    size_t expected_payload_size;
    if (ggml_rocmfp3_ple_code_payload_size(code_count, &expected_payload_size) != GGML_ROCMFP3_PLE_OK || payload_size != expected_payload_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    for (size_t i = 0; i < code_count; ++i) {
        if (codes[i] > 7) {
            return GGML_ROCMFP3_PLE_INVALID_CODE;
        }
    }
    // Store each eight-code group as one LSB-first 24-bit stream.
    for (size_t i = 0, j = 0; i < code_count; i += 8, j += 3) {
        payload[j + 0] = (uint8_t) ((codes[i + 0] & 7) | ((codes[i + 1] & 7) << 3) | ((codes[i + 2] & 3) << 6));
        payload[j + 1] = (uint8_t) (((codes[i + 2] >> 2) & 1) | ((codes[i + 3] & 7) << 1) | ((codes[i + 4] & 7) << 4) | ((codes[i + 5] & 1) << 7));
        payload[j + 2] = (uint8_t) (((codes[i + 5] >> 1) & 3) | ((codes[i + 6] & 7) << 2) | ((codes[i + 7] & 7) << 5));
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_unpack_codes3(
        const uint8_t * payload, size_t payload_size,
              uint8_t * codes, size_t code_count) {
    if (payload == NULL || codes == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    size_t expected_payload_size;
    if (ggml_rocmfp3_ple_code_payload_size(code_count, &expected_payload_size) != GGML_ROCMFP3_PLE_OK || payload_size != expected_payload_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    for (size_t i = 0, j = 0; i < payload_size; i += 3, j += 8) {
        const uint8_t a = payload[i + 0];
        const uint8_t b = payload[i + 1];
        const uint8_t c = payload[i + 2];
        codes[j + 0] = a & 7;
        codes[j + 1] = (a >> 3) & 7;
        codes[j + 2] = (uint8_t) (((a >> 6) & 3) | ((b & 1) << 2));
        codes[j + 3] = (b >> 1) & 7;
        codes[j + 4] = (b >> 4) & 7;
        codes[j + 5] = (uint8_t) (((b >> 7) & 1) | ((c & 3) << 1));
        codes[j + 6] = (c >> 2) & 7;
        codes[j + 7] = (c >> 5) & 7;
    }
    return GGML_ROCMFP3_PLE_OK;
}

static uint8_t select_code(float value, float scale) {
    if (scale <= 0.0f) {
        return 0;
    }
    const float inverse = f32_div(1.0f, scale);
    const float magnitude = fabsf(f32_mul(value, inverse));
    uint8_t code;
    if (magnitude <= 0.5f) {
        code = 0;
    } else if (magnitude <= 1.5f) {
        code = 1;
    } else if (magnitude <= 3.0f) {
        code = 2;
    } else {
        code = 3;
    }
    if (code != 0 && value < 0.0f) {
        code |= 4;
    }
    return code;
}

static void select_g16(const float * values, uint8_t * selected_codes, uint8_t * selected_metadata) {
    float best_error = INFINITY;
    uint8_t candidate_codes[16];
    for (int metadata = 0; metadata <= 255; ++metadata) {
        const float scale = ggml_rocmfp3_ple_ue4m4_decode((uint8_t) metadata);
        float error = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const uint8_t code = select_code(values[i], scale);
            const float reconstructed = f32_mul(scale, (float) fp3_codebook[code]);
            const float delta = f32_sub(values[i], reconstructed);
            candidate_codes[i] = code;
            error = f32_add(error, f32_mul(delta, delta));
        }
        if (metadata == 0 || error < best_error) {
            best_error = error;
            *selected_metadata = (uint8_t) metadata;
            memcpy(selected_codes, candidate_codes, sizeof(candidate_codes));
        }
    }
}

static uint8_t select_rz_s3_code(float value, float scale, int mode) {
    uint8_t best_code = 0;
    float best_error = INFINITY;
    for (uint8_t code = 0; code < 8; ++code) {
        const float reconstructed = f32_mul(scale, (float) rz_s3_codebooks[mode][code]);
        const float delta = f32_sub(value, reconstructed);
        const float error = f32_mul(delta, delta);
        if (code == 0 || error < best_error) {
            best_error = error;
            best_code = code;
        }
    }
    return best_code;
}

static void select_g16_rz_s3(const float * values, uint8_t * selected_codes, uint8_t * selected_metadata) {
    float best_error = INFINITY;
    uint8_t candidate_codes[16];
    for (int mode = 0; mode < 2; ++mode) {
        for (int raw = 0; raw < 0x7f; ++raw) {
            float scale;
            GGML_ASSERT(ggml_rocmfp3_ple_ue4m3_decode((uint8_t) raw, &scale) == GGML_ROCMFP3_PLE_OK);
            float error = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const uint8_t code = select_rz_s3_code(values[i], scale, mode);
                const float reconstructed = f32_mul(scale, (float) rz_s3_codebooks[mode][code]);
                const float delta = f32_sub(values[i], reconstructed);
                candidate_codes[i] = code;
                error = f32_add(error, f32_mul(delta, delta));
            }
            if ((mode == 0 && raw == 0) || error < best_error) {
                best_error = error;
                *selected_metadata = (uint8_t) ((mode << 7) | raw);
                memcpy(selected_codes, candidate_codes, sizeof(candidate_codes));
            }
        }
    }
}

static int validate_finite(const float * src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(src[i])) {
            return GGML_ROCMFP3_PLE_NONFINITE;
        }
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_quantize_qk32(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_count == 0 || src_count % 32 != 0) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const size_t block_count = src_count / 32;
    if (block_count > SIZE_MAX / sizeof(block_q3_ple_ue4m4_g16) || dst_size != block_count * sizeof(block_q3_ple_ue4m4_g16)) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const int finite_status = validate_finite(src, src_count);
    if (finite_status != GGML_ROCMFP3_PLE_OK) {
        return finite_status;
    }
    block_q3_ple_ue4m4_g16 * blocks = (block_q3_ple_ue4m4_g16 *) dst;
    for (size_t block = 0; block < block_count; ++block) {
        uint8_t codes[32];
        select_g16(src + block * 32 + 0, codes + 0, &blocks[block].scales[0]);
        select_g16(src + block * 32 + 16, codes + 16, &blocks[block].scales[1]);
        const int status = ggml_rocmfp3_ple_pack_codes3(codes, 32, blocks[block].qs, sizeof(blocks[block].qs));
        if (status != GGML_ROCMFP3_PLE_OK) {
            return status;
        }
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_dequantize_qk32(
        const void * src, size_t src_size,
             float * dst, size_t dst_count) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_size == 0 || src_size % sizeof(block_q3_ple_ue4m4_g16) != 0) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const size_t block_count = src_size / sizeof(block_q3_ple_ue4m4_g16);
    if (block_count > SIZE_MAX / 32 || dst_count != block_count * 32) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const block_q3_ple_ue4m4_g16 * blocks = (const block_q3_ple_ue4m4_g16 *) src;
    for (size_t block = 0; block < block_count; ++block) {
        uint8_t codes[32];
        const int status = ggml_rocmfp3_ple_unpack_codes3(blocks[block].qs, sizeof(blocks[block].qs), codes, 32);
        if (status != GGML_ROCMFP3_PLE_OK) {
            return status;
        }
        for (int group = 0; group < 2; ++group) {
            const float scale = ggml_rocmfp3_ple_ue4m4_decode(blocks[block].scales[group]);
            for (int i = 0; i < 16; ++i) {
                const size_t index = block * 32 + group * 16 + i;
                dst[index] = f32_mul(scale, (float) fp3_codebook[codes[group * 16 + i]]);
            }
        }
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_quantize_k160_rz_s3(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_count != 160 || dst_size != sizeof(block_q3_ple_k160_rz_s3)) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const int finite_status = validate_finite(src, src_count);
    if (finite_status != GGML_ROCMFP3_PLE_OK) {
        return finite_status;
    }

    block_q3_ple_k160_rz_s3 candidate;
    uint8_t codes[160];
    for (int group = 0; group < 10; ++group) {
        select_g16_rz_s3(src + group * 16, codes + group * 16, &candidate.scales[group]);
    }
    const int status = ggml_rocmfp3_ple_pack_codes3(codes, 160, candidate.qs, sizeof(candidate.qs));
    if (status != GGML_ROCMFP3_PLE_OK) {
        return status;
    }
    memcpy(dst, &candidate, sizeof(candidate));
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_dequantize_k160_rz_s3(
        const void * src, size_t src_size,
             float * dst, size_t dst_count) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_size != sizeof(block_q3_ple_k160_rz_s3) || dst_count != 160) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const block_q3_ple_k160_rz_s3 * block = (const block_q3_ple_k160_rz_s3 *) src;
    for (int group = 0; group < 10; ++group) {
        if ((block->scales[group] & 0x7f) == 0x7f) {
            return GGML_ROCMFP3_PLE_INVALID_CODE;
        }
    }
    uint8_t codes[160];
    const int unpack_status = ggml_rocmfp3_ple_unpack_codes3(block->qs, sizeof(block->qs), codes, 160);
    if (unpack_status != GGML_ROCMFP3_PLE_OK) {
        return unpack_status;
    }
    float candidate[160];
    for (int group = 0; group < 10; ++group) {
        const uint8_t metadata = block->scales[group];
        const int mode = metadata >> 7;
        float scale;
        GGML_ASSERT(ggml_rocmfp3_ple_ue4m3_decode(metadata & 0x7f, &scale) == GGML_ROCMFP3_PLE_OK);
        for (int i = 0; i < 16; ++i) {
            const int index = group * 16 + i;
            candidate[index] = f32_mul(scale, (float) rz_s3_codebooks[mode][codes[index]]);
        }
    }
    memcpy(dst, candidate, sizeof(candidate));
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_quantize_k160(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_count != 160 || dst_size != sizeof(block_q3_ple_k160_ue4m4)) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const int finite_status = validate_finite(src, src_count);
    if (finite_status != GGML_ROCMFP3_PLE_OK) {
        return finite_status;
    }
    block_q3_ple_k160_ue4m4 * block = (block_q3_ple_k160_ue4m4 *) dst;
    uint8_t codes[160];
    for (int group = 0; group < 10; ++group) {
        select_g16(src + group * 16, codes + group * 16, &block->scales[group]);
    }
    const int status = ggml_rocmfp3_ple_pack_codes3(codes, 160, block->qs, sizeof(block->qs));
    return status;
}

int ggml_rocmfp3_ple_dequantize_k160(
        const void * src, size_t src_size,
             float * dst, size_t dst_count) {
    if (src == NULL || dst == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (src_size != sizeof(block_q3_ple_k160_ue4m4) || dst_count != 160) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const block_q3_ple_k160_ue4m4 * block = (const block_q3_ple_k160_ue4m4 *) src;
    uint8_t codes[160];
    const int status = ggml_rocmfp3_ple_unpack_codes3(block->qs, sizeof(block->qs), codes, 160);
    if (status != GGML_ROCMFP3_PLE_OK) {
        return status;
    }
    for (int group = 0; group < 10; ++group) {
        const float scale = ggml_rocmfp3_ple_ue4m4_decode(block->scales[group]);
        for (int i = 0; i < 16; ++i) {
            const int index = group * 16 + i;
            dst[index] = f32_mul(scale, (float) fp3_codebook[codes[index]]);
        }
    }
    return GGML_ROCMFP3_PLE_OK;
}

void quantize_row_q3_ple_ue4m4_g16_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_ue4m4_g16 * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k > 0 && k % 32 == 0);
    GGML_ASSERT(ggml_rocmfp3_ple_quantize_qk32(src, (size_t) k, dst, (size_t) k / 32 * sizeof(*dst)) == GGML_ROCMFP3_PLE_OK);
}

void dequantize_row_q3_ple_ue4m4_g16(
        const block_q3_ple_ue4m4_g16 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k > 0 && k % 32 == 0);
    GGML_ASSERT(ggml_rocmfp3_ple_dequantize_qk32(src, (size_t) k / 32 * sizeof(*src), dst, (size_t) k) == GGML_ROCMFP3_PLE_OK);
}

void quantize_row_q3_ple_k160_ue4m4_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_k160_ue4m4 * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k == 160);
    GGML_ASSERT(ggml_rocmfp3_ple_quantize_k160(src, (size_t) k, dst, sizeof(*dst)) == GGML_ROCMFP3_PLE_OK);
}

void dequantize_row_q3_ple_k160_ue4m4(
        const block_q3_ple_k160_ue4m4 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k == 160);
    GGML_ASSERT(ggml_rocmfp3_ple_dequantize_k160(src, sizeof(*src), dst, (size_t) k) == GGML_ROCMFP3_PLE_OK);
}

void quantize_row_q3_ple_k160_rz_s3_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_k160_rz_s3 * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k == 160);
    GGML_ASSERT(ggml_rocmfp3_ple_quantize_k160_rz_s3(src, (size_t) k, dst, sizeof(*dst)) == GGML_ROCMFP3_PLE_OK);
}

void dequantize_row_q3_ple_k160_rz_s3(
        const block_q3_ple_k160_rz_s3 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k) {
    GGML_ASSERT(k == 160);
    GGML_ASSERT(ggml_rocmfp3_ple_dequantize_k160_rz_s3(src, sizeof(*src), dst, (size_t) k) == GGML_ROCMFP3_PLE_OK);
}

size_t ggml_rocmfp3_ple_quantize_rows(
        enum ggml_type type,
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row) {
    GGML_ASSERT(src != NULL && dst != NULL);
    GGML_ASSERT(nrows >= 0);
    GGML_ASSERT(ggml_rocmfp3_ple_validate_row_width(type, n_per_row));
    GGML_ASSERT(nrows == 0 || (size_t) nrows <= SIZE_MAX / (size_t) n_per_row);
    const size_t row_size = ggml_row_size(type, n_per_row);
    GGML_ASSERT(nrows == 0 || (size_t) nrows <= SIZE_MAX / row_size);
    for (int64_t row = 0; row < nrows; ++row) {
        int status;
        if (type == GGML_TYPE_Q3_PLE_UE4M4_G16) {
            status = ggml_rocmfp3_ple_quantize_qk32(src + (size_t) row * (size_t) n_per_row, (size_t) n_per_row, (uint8_t *) dst + (size_t) row * row_size, row_size);
        } else if (type == GGML_TYPE_Q3_PLE_K160_UE4M4) {
            status = ggml_rocmfp3_ple_quantize_k160(src + (size_t) row * (size_t) n_per_row, (size_t) n_per_row, (uint8_t *) dst + (size_t) row * row_size, row_size);
        } else {
            GGML_ASSERT(type == GGML_TYPE_Q3_PLE_K160_RZ_S3);
            status = ggml_rocmfp3_ple_quantize_k160_rz_s3(src + (size_t) row * (size_t) n_per_row, (size_t) n_per_row, (uint8_t *) dst + (size_t) row * row_size, row_size);
        }
        GGML_ASSERT(status == GGML_ROCMFP3_PLE_OK);
    }
    return (size_t) nrows * row_size;
}

static bool sha256_nonzero(const uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]) {
    uint8_t combined = 0;
    for (size_t i = 0; i < GGML_ROCMFP3_PLE_SHA256_BYTES; ++i) {
        combined |= digest[i];
    }
    return combined != 0;
}

int ggml_rocmfp3_ple_page_count(uint64_t row_count, uint64_t * page_count) {
    if (page_count == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (row_count == 0) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    *page_count = 1 + (row_count - 1) / GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
    return GGML_ROCMFP3_PLE_OK;
}

static int bundle_core_validate(const ggml_rocmfp3_ple_bundle_v1 * bundle) {
    if (bundle == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    uint64_t expected_page_count;
    if (bundle->version != GGML_ROCMFP3_PLE_BUNDLE_VERSION ||
        bundle->wire_type != (uint32_t) GGML_TYPE_Q3_PLE_K160_UE4M4 ||
        bundle->wire_type >= (uint32_t) GGML_TYPE_COUNT ||
        bundle->row_width != QK_Q3_PLE_K160_UE4M4 ||
        bundle->row_bytes != sizeof(block_q3_ple_k160_ue4m4) ||
        bundle->row_count == 0 ||
        bundle->head_count == 0 ||
        (bundle->layout != GGML_ROCMFP3_PLE_LAYOUT_JOINED && bundle->layout != GGML_ROCMFP3_PLE_LAYOUT_PER_HEAD) ||
        bundle->page_bytes != GGML_ROCMFP3_PLE_PAGE_BYTES ||
        bundle->page_trailer_bytes != GGML_ROCMFP3_PLE_PAGE_TRAILER_BYTES ||
        bundle->rows_per_page != GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE ||
        bundle->integrity_policy != GGML_ROCMFP3_PLE_INTEGRITY_SHA256_BUNDLE_V1 ||
        bundle->cache_policy != GGML_ROCMFP3_PLE_CACHE_EMPTY_FIRST_RR_FIXTURE_V1 ||
        bundle->has_mtp > 1 ||
        sha256_nonzero(bundle->mtp_sha256) != (bundle->has_mtp == 1) ||
        ggml_rocmfp3_ple_page_count(bundle->row_count, &expected_page_count) != GGML_ROCMFP3_PLE_OK ||
        bundle->page_count != expected_page_count ||
        bundle->cache_slot_count == 0 ||
        bundle->cache_slot_count > UINT64_MAX / GGML_ROCMFP3_PLE_PAGE_BYTES ||
        bundle->cache_slot_count > UINT64_MAX / GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES ||
        bundle->host_cache_bytes != bundle->cache_slot_count * GGML_ROCMFP3_PLE_PAGE_BYTES ||
        bundle->device_cache_bytes != bundle->cache_slot_count * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES ||
        (bundle->available_ops & ~GGML_ROCMFP3_PLE_OP_ALL) != 0 ||
        (bundle->qualified_ops & ~GGML_ROCMFP3_PLE_OP_ALL) != 0 ||
        (bundle->qualified_ops & ~bundle->available_ops) != 0 ||
        (bundle->available_ops & (GGML_ROCMFP3_PLE_OP_SERIALIZE | GGML_ROCMFP3_PLE_OP_PAGE_CODEC)) !=
            (GGML_ROCMFP3_PLE_OP_SERIALIZE | GGML_ROCMFP3_PLE_OP_PAGE_CODEC) ||
        !sha256_nonzero(bundle->bundle_sha256) ||
        !sha256_nonzero(bundle->logical_name_sha256) ||
        !sha256_nonzero(bundle->descriptor_sha256) ||
        !sha256_nonzero(bundle->target_sha256) ||
        !sha256_nonzero(bundle->runtime_sha256) ||
        !sha256_nonzero(bundle->payload_sha256) ||
        !sha256_nonzero(bundle->source_manifest_sha256) ||
        !sha256_nonzero(bundle->producer_sha256)) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }
    if (bundle->row_count > SIZE_MAX / bundle->row_bytes) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_bundle_validate(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count) {
    const int core_status = bundle_core_validate(bundle);
    if (core_status != GGML_ROCMFP3_PLE_OK) {
        return core_status;
    }
    if (head_offsets == NULL || head_row_counts == NULL || head_array_count != bundle->head_count) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }
    uint64_t expected_offset = 0;
    for (size_t head = 0; head < head_array_count; ++head) {
        if (head_offsets[head] != expected_offset || head_row_counts[head] == 0 || head_row_counts[head] > UINT64_MAX - expected_offset) {
            return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
        }
        expected_offset += head_row_counts[head];
    }
    if (expected_offset != bundle->row_count) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }
    uint8_t descriptor[GGML_ROCMFP3_PLE_SHA256_BYTES];
    const int descriptor_status = ggml_rocmfp3_ple_descriptor_sha256(
            bundle, head_offsets, head_row_counts, head_array_count, descriptor);
    if (descriptor_status != GGML_ROCMFP3_PLE_OK) {
        return descriptor_status;
    }
    return memcmp(descriptor, bundle->descriptor_sha256, sizeof(descriptor)) == 0 ?
        GGML_ROCMFP3_PLE_OK : GGML_ROCMFP3_PLE_BINDING_MISMATCH;
}

int ggml_rocmfp3_ple_bundle_operation_state(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t operation) {
    if (bundle == NULL || operation == 0 || (operation & (operation - 1)) != 0 || (operation & ~GGML_ROCMFP3_PLE_OP_ALL) != 0) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if ((bundle->qualified_ops & operation) != 0) {
        return GGML_ROCMFP3_PLE_OPERATION_QUALIFIED;
    }
    if ((bundle->available_ops & operation) != 0) {
        return GGML_ROCMFP3_PLE_OPERATION_AVAILABLE;
    }
    return GGML_ROCMFP3_PLE_OPERATION_CLOSED;
}

typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t block[64];
    size_t used;
} ple_sha256_ctx;

static uint32_t sha256_rotr(uint32_t value, unsigned int shift) {
    return (value >> shift) | (value << (32 - shift));
}

static void sha256_transform(ple_sha256_ctx * ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        UINT32_C(0x428a2f98), UINT32_C(0x71374491), UINT32_C(0xb5c0fbcf), UINT32_C(0xe9b5dba5),
        UINT32_C(0x3956c25b), UINT32_C(0x59f111f1), UINT32_C(0x923f82a4), UINT32_C(0xab1c5ed5),
        UINT32_C(0xd807aa98), UINT32_C(0x12835b01), UINT32_C(0x243185be), UINT32_C(0x550c7dc3),
        UINT32_C(0x72be5d74), UINT32_C(0x80deb1fe), UINT32_C(0x9bdc06a7), UINT32_C(0xc19bf174),
        UINT32_C(0xe49b69c1), UINT32_C(0xefbe4786), UINT32_C(0x0fc19dc6), UINT32_C(0x240ca1cc),
        UINT32_C(0x2de92c6f), UINT32_C(0x4a7484aa), UINT32_C(0x5cb0a9dc), UINT32_C(0x76f988da),
        UINT32_C(0x983e5152), UINT32_C(0xa831c66d), UINT32_C(0xb00327c8), UINT32_C(0xbf597fc7),
        UINT32_C(0xc6e00bf3), UINT32_C(0xd5a79147), UINT32_C(0x06ca6351), UINT32_C(0x14292967),
        UINT32_C(0x27b70a85), UINT32_C(0x2e1b2138), UINT32_C(0x4d2c6dfc), UINT32_C(0x53380d13),
        UINT32_C(0x650a7354), UINT32_C(0x766a0abb), UINT32_C(0x81c2c92e), UINT32_C(0x92722c85),
        UINT32_C(0xa2bfe8a1), UINT32_C(0xa81a664b), UINT32_C(0xc24b8b70), UINT32_C(0xc76c51a3),
        UINT32_C(0xd192e819), UINT32_C(0xd6990624), UINT32_C(0xf40e3585), UINT32_C(0x106aa070),
        UINT32_C(0x19a4c116), UINT32_C(0x1e376c08), UINT32_C(0x2748774c), UINT32_C(0x34b0bcb5),
        UINT32_C(0x391c0cb3), UINT32_C(0x4ed8aa4a), UINT32_C(0x5b9cca4f), UINT32_C(0x682e6ff3),
        UINT32_C(0x748f82ee), UINT32_C(0x78a5636f), UINT32_C(0x84c87814), UINT32_C(0x8cc70208),
        UINT32_C(0x90befffa), UINT32_C(0xa4506ceb), UINT32_C(0xbef9a3f7), UINT32_C(0xc67178f2),
    };
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) block[4 * i + 0] << 24) |
               ((uint32_t) block[4 * i + 1] << 16) |
               ((uint32_t) block[4 * i + 2] << 8) |
               ((uint32_t) block[4 * i + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];
    for (size_t i = 0; i < 64; ++i) {
        const uint32_t sum1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        const uint32_t choice = (e & f) ^ (~e & g);
        const uint32_t temp1 = h + sum1 + choice + k[i] + w[i];
        const uint32_t sum0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = sum0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(ple_sha256_ctx * ctx) {
    static const uint32_t initial[8] = {
        UINT32_C(0x6a09e667), UINT32_C(0xbb67ae85), UINT32_C(0x3c6ef372), UINT32_C(0xa54ff53a),
        UINT32_C(0x510e527f), UINT32_C(0x9b05688c), UINT32_C(0x1f83d9ab), UINT32_C(0x5be0cd19),
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->total_bytes = 0;
    ctx->used = 0;
}

static void sha256_update(ple_sha256_ctx * ctx, const uint8_t * data, size_t size) {
    ctx->total_bytes += size;
    while (size > 0) {
        const size_t available = sizeof(ctx->block) - ctx->used;
        const size_t take = size < available ? size : available;
        memcpy(ctx->block + ctx->used, data, take);
        ctx->used += take;
        data += take;
        size -= take;
        if (ctx->used == sizeof(ctx->block)) {
            sha256_transform(ctx, ctx->block);
            ctx->used = 0;
        }
    }
}

static void sha256_final(ple_sha256_ctx * ctx, uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]) {
    const uint64_t bit_count = ctx->total_bytes * 8;
    ctx->block[ctx->used++] = 0x80;
    if (ctx->used > 56) {
        memset(ctx->block + ctx->used, 0, sizeof(ctx->block) - ctx->used);
        sha256_transform(ctx, ctx->block);
        ctx->used = 0;
    }
    memset(ctx->block + ctx->used, 0, 56 - ctx->used);
    for (size_t i = 0; i < 8; ++i) {
        ctx->block[56 + i] = (uint8_t) (bit_count >> (56 - 8 * i));
    }
    sha256_transform(ctx, ctx->block);
    for (size_t i = 0; i < 8; ++i) {
        digest[4 * i + 0] = (uint8_t) (ctx->state[i] >> 24);
        digest[4 * i + 1] = (uint8_t) (ctx->state[i] >> 16);
        digest[4 * i + 2] = (uint8_t) (ctx->state[i] >> 8);
        digest[4 * i + 3] = (uint8_t) ctx->state[i];
    }
}

static void sha256_bytes(const uint8_t * data, size_t size, uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]) {
    ple_sha256_ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, size);
    sha256_final(&ctx, digest);
}

static void write_u16_le(uint8_t * dst, uint16_t value) {
    dst[0] = (uint8_t) value;
    dst[1] = (uint8_t) (value >> 8);
}

static uint16_t read_u16_le(const uint8_t * src) {
    return (uint16_t) src[0] | ((uint16_t) src[1] << 8);
}

static void write_u32_le(uint8_t * dst, uint32_t value) {
    for (size_t i = 0; i < 4; ++i) {
        dst[i] = (uint8_t) (value >> (8 * i));
    }
}

static void write_u64_le(uint8_t * dst, uint64_t value) {
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = (uint8_t) (value >> (8 * i));
    }
}

static uint64_t read_u64_le(const uint8_t * src) {
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) {
        value |= (uint64_t) src[i] << (8 * i);
    }
    return value;
}

int ggml_rocmfp3_ple_descriptor_sha256(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]) {
    if (bundle == NULL || digest == NULL || head_offsets == NULL || head_row_counts == NULL ||
        bundle->wire_type != (uint32_t) GGML_TYPE_Q3_PLE_K160_UE4M4 ||
        bundle->row_width != QK_Q3_PLE_K160_UE4M4 ||
        bundle->row_bytes != sizeof(block_q3_ple_k160_ue4m4) ||
        bundle->row_count == 0 || bundle->head_count == 0 ||
        head_array_count != bundle->head_count ||
        !sha256_nonzero(bundle->logical_name_sha256) || !sha256_nonzero(bundle->payload_sha256)) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }
    uint64_t expected_offset = 0;
    for (size_t head = 0; head < head_array_count; ++head) {
        if (head_offsets[head] != expected_offset || head_row_counts[head] == 0 ||
            head_row_counts[head] > UINT64_MAX - expected_offset) {
            return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
        }
        expected_offset += head_row_counts[head];
    }
    if (expected_offset != bundle->row_count) {
        return GGML_ROCMFP3_PLE_INVALID_MANIFEST;
    }

    ple_sha256_ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, (const uint8_t *) "PLEDSC1\0", 8);
    uint8_t fixed[24];
    write_u32_le(fixed + 0, bundle->wire_type);
    write_u32_le(fixed + 4, bundle->row_width);
    write_u32_le(fixed + 8, bundle->row_bytes);
    write_u32_le(fixed + 12, bundle->head_count);
    write_u64_le(fixed + 16, bundle->row_count);
    sha256_update(&ctx, fixed, sizeof(fixed));
    sha256_update(&ctx, bundle->logical_name_sha256, GGML_ROCMFP3_PLE_SHA256_BYTES);
    sha256_update(&ctx, bundle->payload_sha256, GGML_ROCMFP3_PLE_SHA256_BYTES);
    for (size_t head = 0; head < head_array_count; ++head) {
        uint8_t pair[16];
        write_u64_le(pair + 0, head_offsets[head]);
        write_u64_le(pair + 8, head_row_counts[head]);
        sha256_update(&ctx, pair, sizeof(pair));
    }
    sha256_final(&ctx, digest);
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_payload_validate(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint8_t * rows,
        size_t rows_size) {
    const int bundle_status = bundle_core_validate(bundle);
    if (bundle_status != GGML_ROCMFP3_PLE_OK) {
        return bundle_status;
    }
    if (rows == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    const size_t expected_size = (size_t) bundle->row_count * bundle->row_bytes;
    if (rows_size != expected_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES];
    sha256_bytes(rows, rows_size, digest);
    return memcmp(digest, bundle->payload_sha256, sizeof(digest)) == 0 ?
        GGML_ROCMFP3_PLE_OK : GGML_ROCMFP3_PLE_HASH_MISMATCH;
}

static void page_bound_sha256(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        uint16_t valid_rows,
        const uint8_t page_data[GGML_ROCMFP3_PLE_PAGE_DATA_BYTES],
        uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]) {
    ple_sha256_ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, bundle->bundle_sha256, GGML_ROCMFP3_PLE_SHA256_BYTES);
    uint8_t geometry[10];
    write_u64_le(geometry + 0, page_index);
    write_u16_le(geometry + 8, valid_rows);
    sha256_update(&ctx, geometry, sizeof(geometry));
    sha256_update(&ctx, page_data, GGML_ROCMFP3_PLE_PAGE_DATA_BYTES);
    sha256_final(&ctx, digest);
}

static int page_geometry(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        uint64_t * first_row,
        uint16_t * valid_rows,
        size_t * rows_size) {
    const int bundle_status = bundle_core_validate(bundle);
    if (bundle_status != GGML_ROCMFP3_PLE_OK) {
        return bundle_status;
    }
    if (page_index >= bundle->page_count || page_index > UINT64_MAX / bundle->rows_per_page) {
        return GGML_ROCMFP3_PLE_INVALID_PAGE;
    }
    const uint64_t first = page_index * bundle->rows_per_page;
    const uint64_t remaining = bundle->row_count - first;
    const uint16_t count = (uint16_t) (remaining < bundle->rows_per_page ? remaining : bundle->rows_per_page);
    *first_row = first;
    *valid_rows = count;
    *rows_size = (size_t) count * bundle->row_bytes;
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_encode_page(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        const uint8_t * rows,
        size_t rows_size,
        uint8_t * page,
        size_t page_size) {
    if (rows == NULL || page == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (page_size != GGML_ROCMFP3_PLE_PAGE_BYTES) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    uint64_t first_row;
    uint16_t valid_rows;
    size_t expected_rows_size;
    const int geometry_status = page_geometry(bundle, page_index, &first_row, &valid_rows, &expected_rows_size);
    if (geometry_status != GGML_ROCMFP3_PLE_OK) {
        return geometry_status;
    }
    if (rows_size != expected_rows_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    uint8_t encoded[GGML_ROCMFP3_PLE_PAGE_BYTES];
    memset(encoded, 0, sizeof(encoded));
    memmove(encoded, rows, rows_size);
    uint8_t * trailer = encoded + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES;
    memcpy(trailer, "PLEK1601", 8);
    write_u16_le(trailer + 8, GGML_ROCMFP3_PLE_BUNDLE_VERSION);
    write_u16_le(trailer + 10, (uint16_t) GGML_TYPE_Q3_PLE_K160_UE4M4);
    write_u16_le(trailer + 12, valid_rows);
    write_u16_le(trailer + 14, 1);
    write_u64_le(trailer + 16, page_index);
    write_u64_le(trailer + 24, first_row);
    page_bound_sha256(bundle, page_index, valid_rows, encoded, trailer + 32);
    memcpy(trailer + 64, bundle->bundle_sha256, GGML_ROCMFP3_PLE_SHA256_BYTES);
    memmove(page, encoded, sizeof(encoded));
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_decode_page(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        const uint8_t * page,
        size_t page_size,
        uint8_t * rows,
        size_t rows_size,
        ggml_rocmfp3_ple_page_info * info) {
    if (page == NULL || rows == NULL || info == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (page_size != GGML_ROCMFP3_PLE_PAGE_BYTES) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    uint64_t first_row;
    uint16_t valid_rows;
    size_t expected_rows_size;
    const int geometry_status = page_geometry(bundle, page_index, &first_row, &valid_rows, &expected_rows_size);
    if (geometry_status != GGML_ROCMFP3_PLE_OK) {
        return geometry_status;
    }
    if (rows_size != expected_rows_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    const uint8_t * trailer = page + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES;
    if (memcmp(trailer, "PLEK1601", 8) != 0 ||
        read_u16_le(trailer + 8) != GGML_ROCMFP3_PLE_BUNDLE_VERSION ||
        read_u16_le(trailer + 10) != GGML_TYPE_Q3_PLE_K160_UE4M4 ||
        read_u16_le(trailer + 12) != valid_rows ||
        read_u16_le(trailer + 14) != 1 ||
        read_u64_le(trailer + 16) != page_index ||
        read_u64_le(trailer + 24) != first_row) {
        return GGML_ROCMFP3_PLE_INVALID_PAGE;
    }
    if (memcmp(trailer + 64, bundle->bundle_sha256, GGML_ROCMFP3_PLE_SHA256_BYTES) != 0) {
        return GGML_ROCMFP3_PLE_BINDING_MISMATCH;
    }
    for (size_t i = expected_rows_size; i < GGML_ROCMFP3_PLE_PAGE_DATA_BYTES; ++i) {
        if (page[i] != 0) {
            return GGML_ROCMFP3_PLE_INVALID_PAGE;
        }
    }
    uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES];
    page_bound_sha256(bundle, page_index, valid_rows, page, digest);
    if (memcmp(digest, trailer + 32, sizeof(digest)) != 0) {
        return GGML_ROCMFP3_PLE_HASH_MISMATCH;
    }
    ggml_rocmfp3_ple_page_info decoded_info;
    decoded_info.page_index = page_index;
    decoded_info.first_row = first_row;
    decoded_info.valid_rows = valid_rows;
    memcpy(decoded_info.page_sha256, digest, sizeof(digest));
    memmove(rows, page, rows_size);
    *info = decoded_info;
    return GGML_ROCMFP3_PLE_OK;
}

static int compare_u64(const void * lhs, const void * rhs) {
    const uint64_t a = *(const uint64_t *) lhs;
    const uint64_t b = *(const uint64_t *) rhs;
    return (a > b) - (a < b);
}

static bool ranges_overlap(
        const void * lhs,
        size_t lhs_count,
        size_t lhs_element_size,
        const void * rhs,
        size_t rhs_count,
        size_t rhs_element_size);

int ggml_rocmfp3_ple_plan_rows(
        const int64_t * rows,
        size_t request_count,
        uint64_t row_count,
        uint64_t * scratch_pages,
        size_t scratch_capacity,
        uint64_t * unique_pages,
        uint32_t * request_page_indices,
        uint16_t * request_row_offsets,
        size_t output_capacity,
        size_t * unique_count) {
    if (unique_count == NULL || row_count == 0) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (request_count == 0) {
        *unique_count = 0;
        return GGML_ROCMFP3_PLE_OK;
    }
    if (rows == NULL || scratch_pages == NULL || unique_pages == NULL || request_page_indices == NULL || request_row_offsets == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (request_count > UINT32_MAX || scratch_capacity < request_count || output_capacity < request_count) {
        return GGML_ROCMFP3_PLE_CAPACITY;
    }
    if (ranges_overlap(rows, request_count, sizeof(*rows), scratch_pages, request_count, sizeof(*scratch_pages)) ||
        ranges_overlap(rows, request_count, sizeof(*rows), unique_pages, request_count, sizeof(*unique_pages)) ||
        ranges_overlap(rows, request_count, sizeof(*rows), request_page_indices, request_count, sizeof(*request_page_indices)) ||
        ranges_overlap(rows, request_count, sizeof(*rows), request_row_offsets, request_count, sizeof(*request_row_offsets)) ||
        ranges_overlap(scratch_pages, request_count, sizeof(*scratch_pages), unique_pages, request_count, sizeof(*unique_pages)) ||
        ranges_overlap(scratch_pages, request_count, sizeof(*scratch_pages), request_page_indices, request_count, sizeof(*request_page_indices)) ||
        ranges_overlap(scratch_pages, request_count, sizeof(*scratch_pages), request_row_offsets, request_count, sizeof(*request_row_offsets)) ||
        ranges_overlap(unique_pages, request_count, sizeof(*unique_pages), request_page_indices, request_count, sizeof(*request_page_indices)) ||
        ranges_overlap(unique_pages, request_count, sizeof(*unique_pages), request_row_offsets, request_count, sizeof(*request_row_offsets)) ||
        ranges_overlap(request_page_indices, request_count, sizeof(*request_page_indices), request_row_offsets, request_count, sizeof(*request_row_offsets)) ||
        ranges_overlap(rows, request_count, sizeof(*rows), unique_count, 1, sizeof(*unique_count)) ||
        ranges_overlap(scratch_pages, request_count, sizeof(*scratch_pages), unique_count, 1, sizeof(*unique_count)) ||
        ranges_overlap(unique_pages, request_count, sizeof(*unique_pages), unique_count, 1, sizeof(*unique_count)) ||
        ranges_overlap(request_page_indices, request_count, sizeof(*request_page_indices), unique_count, 1, sizeof(*unique_count)) ||
        ranges_overlap(request_row_offsets, request_count, sizeof(*request_row_offsets), unique_count, 1, sizeof(*unique_count))) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < request_count; ++i) {
        if (rows[i] < 0 || (uint64_t) rows[i] >= row_count) {
            return GGML_ROCMFP3_PLE_INVALID_ROW;
        }
    }
    for (size_t i = 0; i < request_count; ++i) {
        scratch_pages[i] = (uint64_t) rows[i] / GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
    }
    qsort(scratch_pages, request_count, sizeof(*scratch_pages), compare_u64);
    size_t count = 1;
    for (size_t i = 1; i < request_count; ++i) {
        if (scratch_pages[i] != scratch_pages[i - 1]) {
            ++count;
        }
    }
    size_t out = 0;
    unique_pages[out++] = scratch_pages[0];
    for (size_t i = 1; i < request_count; ++i) {
        if (scratch_pages[i] != scratch_pages[i - 1]) {
            unique_pages[out++] = scratch_pages[i];
        }
    }
    for (size_t i = 0; i < request_count; ++i) {
        const uint64_t page = (uint64_t) rows[i] / GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
        size_t low = 0;
        size_t high = count;
        while (low < high) {
            const size_t mid = low + (high - low) / 2;
            if (unique_pages[mid] < page) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        request_page_indices[i] = (uint32_t) low;
        request_row_offsets[i] = (uint16_t) ((uint64_t) rows[i] % GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE);
    }
    *unique_count = count;
    return GGML_ROCMFP3_PLE_OK;
}

static bool ranges_overlap(
        const void * lhs,
        size_t lhs_count,
        size_t lhs_element_size,
        const void * rhs,
        size_t rhs_count,
        size_t rhs_element_size) {
    if (lhs_count == 0 || rhs_count == 0) {
        return false;
    }
    if (lhs == NULL || rhs == NULL ||
        lhs_count > SIZE_MAX / lhs_element_size || rhs_count > SIZE_MAX / rhs_element_size) {
        return true;
    }
    const size_t lhs_size = lhs_count * lhs_element_size;
    const size_t rhs_size = rhs_count * rhs_element_size;
    const uintptr_t lhs_begin = (uintptr_t) lhs;
    const uintptr_t rhs_begin = (uintptr_t) rhs;
    if (lhs_begin > UINTPTR_MAX - lhs_size || rhs_begin > UINTPTR_MAX - rhs_size) {
        return true;
    }
    const uintptr_t lhs_end = lhs_begin + lhs_size;
    const uintptr_t rhs_end = rhs_begin + rhs_size;
    return lhs_begin < rhs_end && rhs_begin < lhs_end;
}

static bool slot_reserved(const uint32_t * unique_slots, size_t unique_count, uint32_t slot) {
    for (size_t i = 0; i < unique_count; ++i) {
        if (unique_slots[i] == slot) {
            return true;
        }
    }
    return false;
}

int ggml_rocmfp3_ple_plan_cache(
        const uint64_t * unique_pages,
        size_t unique_count,
        uint64_t total_page_count,
        const uint64_t * resident_pages,
        size_t slot_count,
        uint32_t replacement_cursor,
        uint64_t * planned_slot_pages,
        size_t planned_slot_pages_capacity,
        uint32_t * unique_slots,
        size_t unique_slots_capacity,
        uint64_t * miss_pages,
        size_t miss_pages_capacity,
        uint32_t * miss_slots,
        size_t miss_slots_capacity,
        size_t * miss_count,
        uint32_t * new_replacement_cursor) {
    if (total_page_count == 0 || slot_count == 0 || slot_count > UINT32_MAX || replacement_cursor >= slot_count ||
        slot_count > SIZE_MAX / sizeof(*resident_pages) ||
        resident_pages == NULL || planned_slot_pages == NULL || miss_count == NULL || new_replacement_cursor == NULL ||
        (unique_count > 0 && (unique_pages == NULL || unique_slots == NULL || miss_pages == NULL || miss_slots == NULL))) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    if (unique_count > slot_count || planned_slot_pages_capacity < slot_count ||
        unique_slots_capacity < unique_count || miss_pages_capacity < unique_count || miss_slots_capacity < unique_count) {
        return GGML_ROCMFP3_PLE_CAPACITY;
    }
    if (ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), planned_slot_pages, slot_count, sizeof(*planned_slot_pages)) ||
        ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), unique_slots, unique_count, sizeof(*unique_slots)) ||
        ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), miss_pages, unique_count, sizeof(*miss_pages)) ||
        ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), miss_slots, unique_count, sizeof(*miss_slots)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), planned_slot_pages, slot_count, sizeof(*planned_slot_pages)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), unique_slots, unique_count, sizeof(*unique_slots)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), miss_pages, unique_count, sizeof(*miss_pages)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), miss_slots, unique_count, sizeof(*miss_slots)) ||
        ranges_overlap(planned_slot_pages, slot_count, sizeof(*planned_slot_pages), unique_slots, unique_count, sizeof(*unique_slots)) ||
        ranges_overlap(planned_slot_pages, slot_count, sizeof(*planned_slot_pages), miss_pages, unique_count, sizeof(*miss_pages)) ||
        ranges_overlap(planned_slot_pages, slot_count, sizeof(*planned_slot_pages), miss_slots, unique_count, sizeof(*miss_slots)) ||
        ranges_overlap(unique_slots, unique_count, sizeof(*unique_slots), miss_pages, unique_count, sizeof(*miss_pages)) ||
        ranges_overlap(unique_slots, unique_count, sizeof(*unique_slots), miss_slots, unique_count, sizeof(*miss_slots)) ||
        ranges_overlap(miss_pages, unique_count, sizeof(*miss_pages), miss_slots, unique_count, sizeof(*miss_slots)) ||
        ranges_overlap(planned_slot_pages, slot_count, sizeof(*planned_slot_pages), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(planned_slot_pages, slot_count, sizeof(*planned_slot_pages), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(unique_pages, unique_count, sizeof(*unique_pages), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(resident_pages, slot_count, sizeof(*resident_pages), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(unique_slots, unique_count, sizeof(*unique_slots), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(unique_slots, unique_count, sizeof(*unique_slots), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(miss_pages, unique_count, sizeof(*miss_pages), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(miss_pages, unique_count, sizeof(*miss_pages), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(miss_slots, unique_count, sizeof(*miss_slots), miss_count, 1, sizeof(*miss_count)) ||
        ranges_overlap(miss_slots, unique_count, sizeof(*miss_slots), new_replacement_cursor, 1, sizeof(*new_replacement_cursor)) ||
        ranges_overlap(miss_count, 1, sizeof(*miss_count), new_replacement_cursor, 1, sizeof(*new_replacement_cursor))) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < unique_count; ++i) {
        if (unique_pages[i] >= total_page_count || (i > 0 && unique_pages[i - 1] >= unique_pages[i])) {
            return GGML_ROCMFP3_PLE_INVALID_PLAN;
        }
    }
    for (size_t i = 0; i < slot_count; ++i) {
        if (resident_pages[i] != GGML_ROCMFP3_PLE_EMPTY_PAGE && resident_pages[i] >= total_page_count) {
            return GGML_ROCMFP3_PLE_INVALID_PLAN;
        }
        if (resident_pages[i] == GGML_ROCMFP3_PLE_EMPTY_PAGE) {
            continue;
        }
        for (size_t j = i + 1; j < slot_count; ++j) {
            if (resident_pages[i] == resident_pages[j]) {
                return GGML_ROCMFP3_PLE_INVALID_PLAN;
            }
        }
    }

    memcpy(planned_slot_pages, resident_pages, slot_count * sizeof(*resident_pages));
    for (size_t i = 0; i < unique_count; ++i) {
        unique_slots[i] = UINT32_MAX;
        for (size_t slot = 0; slot < slot_count; ++slot) {
            if (resident_pages[slot] == unique_pages[i]) {
                unique_slots[i] = (uint32_t) slot;
                break;
            }
        }
    }

    size_t misses = 0;
    uint32_t cursor = replacement_cursor;
    for (size_t i = 0; i < unique_count; ++i) {
        if (unique_slots[i] != UINT32_MAX) {
            continue;
        }
        uint32_t selected = UINT32_MAX;
        for (size_t slot = 0; slot < slot_count; ++slot) {
            if (planned_slot_pages[slot] == GGML_ROCMFP3_PLE_EMPTY_PAGE && !slot_reserved(unique_slots, unique_count, (uint32_t) slot)) {
                selected = (uint32_t) slot;
                break;
            }
        }
        if (selected == UINT32_MAX) {
            for (size_t scanned = 0; scanned < slot_count; ++scanned) {
                const uint32_t candidate = (uint32_t) ((cursor + scanned) % slot_count);
                if (!slot_reserved(unique_slots, unique_count, candidate)) {
                    selected = candidate;
                    cursor = (candidate + 1) % (uint32_t) slot_count;
                    break;
                }
            }
        }
        GGML_ASSERT(selected != UINT32_MAX);
        planned_slot_pages[selected] = unique_pages[i];
        unique_slots[i] = selected;
        miss_pages[misses] = unique_pages[i];
        miss_slots[misses] = selected;
        ++misses;
    }
    *miss_count = misses;
    *new_replacement_cursor = cursor;
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_split_heads(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        const uint8_t * joined,
        size_t joined_size,
        uint8_t * const * heads,
        const size_t * head_sizes) {
    const int manifest_status = ggml_rocmfp3_ple_bundle_validate(bundle, head_offsets, head_row_counts, head_array_count);
    if (manifest_status != GGML_ROCMFP3_PLE_OK) {
        return manifest_status;
    }
    if (joined == NULL || heads == NULL || head_sizes == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    const size_t expected_joined_size = (size_t) bundle->row_count * bundle->row_bytes;
    if (joined_size != expected_joined_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    for (size_t head = 0; head < head_array_count; ++head) {
        const size_t expected_head_size = (size_t) head_row_counts[head] * bundle->row_bytes;
        if (heads[head] == NULL || head_sizes[head] != expected_head_size) {
            return heads[head] == NULL ? GGML_ROCMFP3_PLE_INVALID_ARGUMENT : GGML_ROCMFP3_PLE_SIZE_MISMATCH;
        }
        if (ranges_overlap(joined, joined_size, 1, heads[head], head_sizes[head], 1)) {
            return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
        }
        for (size_t previous = 0; previous < head; ++previous) {
            if (ranges_overlap(heads[previous], head_sizes[previous], 1, heads[head], head_sizes[head], 1)) {
                return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
            }
        }
    }
    for (size_t head = 0; head < head_array_count; ++head) {
        memmove(heads[head], joined + (size_t) head_offsets[head] * bundle->row_bytes, head_sizes[head]);
    }
    return GGML_ROCMFP3_PLE_OK;
}

int ggml_rocmfp3_ple_join_heads(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        const uint8_t * const * heads,
        const size_t * head_sizes,
        uint8_t * joined,
        size_t joined_size) {
    const int manifest_status = ggml_rocmfp3_ple_bundle_validate(bundle, head_offsets, head_row_counts, head_array_count);
    if (manifest_status != GGML_ROCMFP3_PLE_OK) {
        return manifest_status;
    }
    if (joined == NULL || heads == NULL || head_sizes == NULL) {
        return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
    }
    const size_t expected_joined_size = (size_t) bundle->row_count * bundle->row_bytes;
    if (joined_size != expected_joined_size) {
        return GGML_ROCMFP3_PLE_SIZE_MISMATCH;
    }
    for (size_t head = 0; head < head_array_count; ++head) {
        const size_t expected_head_size = (size_t) head_row_counts[head] * bundle->row_bytes;
        if (heads[head] == NULL || head_sizes[head] != expected_head_size) {
            return heads[head] == NULL ? GGML_ROCMFP3_PLE_INVALID_ARGUMENT : GGML_ROCMFP3_PLE_SIZE_MISMATCH;
        }
        if (ranges_overlap(joined, joined_size, 1, heads[head], head_sizes[head], 1)) {
            return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
        }
        for (size_t previous = 0; previous < head; ++previous) {
            if (ranges_overlap(heads[previous], head_sizes[previous], 1, heads[head], head_sizes[head], 1)) {
                return GGML_ROCMFP3_PLE_INVALID_ARGUMENT;
            }
        }
    }
    for (size_t head = 0; head < head_array_count; ++head) {
        memmove(joined + (size_t) head_offsets[head] * bundle->row_bytes, heads[head], head_sizes[head]);
    }
    return GGML_ROCMFP3_PLE_OK;
}
