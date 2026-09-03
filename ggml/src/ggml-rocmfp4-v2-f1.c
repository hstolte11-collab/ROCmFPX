#include "ggml-rocmfp4-v2-f1.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(ggml_rocmfp4_v2_f1_fast_block) == GGML_ROCMFP4_V2_F1_FAST_BLOCK_BYTES, "F1 FAST block must be 17 bytes");

typedef enum {
    GGML_ROCMFP4_V2_F1_FAMILY_RZ5,
    GGML_ROCMFP4_V2_F1_FAMILY_UE4M4,
} ggml_rocmfp4_v2_f1_family;

typedef struct {
    ggml_rocmfp4_v2_f1_format format;
    ggml_rocmfp4_v2_f1_family family;
    const char * name;
    size_t block_bytes;
    size_t groups;
} ggml_rocmfp4_v2_f1_descriptor;

typedef struct {
    uintptr_t begin;
    uintptr_t end;
} ggml_rocmfp4_v2_f1_span;

static const int8_t ggml_rocmfp4_v2_f1_c10[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
static const int8_t ggml_rocmfp4_v2_f1_rz5_positive[16] = {0, 1, 2, 3, 4, 6, 8, 10, 5, -1, -2, -3, -4, -6, -8, -10};
static const int8_t ggml_rocmfp4_v2_f1_rz5_negative[16] = {0, 1, 2, 3, 4, 6, 8, 10, -5, -1, -2, -3, -4, -6, -8, -10};

static const ggml_rocmfp4_v2_f1_descriptor ggml_rocmfp4_v2_f1_descriptors[] = {
    {GGML_ROCMFP4_V2_F1_Q4_RZ5_FAST, GGML_ROCMFP4_V2_F1_FAMILY_RZ5, "q4_rz5_fast", GGML_ROCMFP4_V2_F1_FAST_BLOCK_BYTES, 1},
    {GGML_ROCMFP4_V2_F1_Q4_UE4M4_FAST, GGML_ROCMFP4_V2_F1_FAMILY_UE4M4, "q4_ue4m4_fast", GGML_ROCMFP4_V2_F1_FAST_BLOCK_BYTES, 1},
};

static const ggml_rocmfp4_v2_f1_descriptor * ggml_rocmfp4_v2_f1_descriptor_for(ggml_rocmfp4_v2_f1_format format) {
    for (size_t index = 0; index < sizeof(ggml_rocmfp4_v2_f1_descriptors)/sizeof(ggml_rocmfp4_v2_f1_descriptors[0]); ++index) {
        if (ggml_rocmfp4_v2_f1_descriptors[index].format == format) {
            return &ggml_rocmfp4_v2_f1_descriptors[index];
        }
    }
    return NULL;
}

static float ggml_rocmfp4_v2_f1_round_f32(float value) {
    volatile float rounded = value;
    return rounded;
}

static bool ggml_rocmfp4_v2_f1_f32_is_finite(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

static ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_float_bytes(int64_t logical_weights, size_t * bytes) {
    if ((uint64_t) logical_weights > SIZE_MAX/sizeof(float)) {
        return GGML_ROCMFP4_V2_F1_OVERFLOW;
    }
    *bytes = (size_t) logical_weights*sizeof(float);
    return GGML_ROCMFP4_V2_F1_OK;
}

static ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_make_span(const void * pointer, size_t length, bool require_float_alignment, ggml_rocmfp4_v2_f1_span * span) {
    if (length == 0) {
        span->begin = 0;
        span->end = 0;
        return GGML_ROCMFP4_V2_F1_OK;
    }
    if (pointer == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT;
    }
    const uintptr_t begin = (uintptr_t) pointer;
    if (require_float_alignment && begin % _Alignof(float) != 0) {
        return GGML_ROCMFP4_V2_F1_MISALIGNED;
    }
    if (length > UINTPTR_MAX - begin) {
        return GGML_ROCMFP4_V2_F1_OVERFLOW;
    }
    span->begin = begin;
    span->end = begin + length;
    return GGML_ROCMFP4_V2_F1_OK;
}

static bool ggml_rocmfp4_v2_f1_spans_overlap(ggml_rocmfp4_v2_f1_span first, ggml_rocmfp4_v2_f1_span second) {
    if (first.begin == first.end || second.begin == second.end) {
        return false;
    }
    return first.begin < second.end && second.begin < first.end;
}

static float ggml_rocmfp4_v2_f1_decode_scale(const ggml_rocmfp4_v2_f1_descriptor * descriptor, uint8_t metadata) {
    if (descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4) {
        const int exponent = metadata >> 4;
        const int mantissa = metadata & 15;
        return exponent == 0 ? ldexpf((float) mantissa, -11) : ldexpf((float) (16 + mantissa), exponent - 12);
    }
    const uint8_t raw = metadata & UINT8_C(0x7f);
    const int exponent = raw >> 3;
    const int mantissa = raw & 7;
    return exponent == 0 ? ldexpf((float) mantissa, -10) : ldexpf((float) (8 + mantissa), exponent - 11);
}

static const int8_t * ggml_rocmfp4_v2_f1_codebook(const ggml_rocmfp4_v2_f1_descriptor * descriptor, uint8_t metadata) {
    const bool mode = (metadata & UINT8_C(0x80)) != 0;
    if (descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_RZ5) {
        return mode ? ggml_rocmfp4_v2_f1_rz5_negative : ggml_rocmfp4_v2_f1_rz5_positive;
    }
    return ggml_rocmfp4_v2_f1_c10;
}

static void ggml_rocmfp4_v2_f1_nearest_code(float source, float scale, const int8_t codebook[16], uint8_t * selected_code, float * selected_delta) {
    uint8_t best_code = 0;
    float best_reconstruction = ggml_rocmfp4_v2_f1_round_f32(scale*(float) codebook[0]);
    float best_delta = ggml_rocmfp4_v2_f1_round_f32(source - best_reconstruction);
    float best_distance = fabsf(best_delta);
    for (uint8_t code = 1; code < 16; ++code) {
        const float reconstruction = ggml_rocmfp4_v2_f1_round_f32(scale*(float) codebook[code]);
        const float delta = ggml_rocmfp4_v2_f1_round_f32(source - reconstruction);
        const float distance = fabsf(delta);
        if (distance < best_distance) {
            best_code = code;
            best_delta = delta;
            best_distance = distance;
        }
    }
    *selected_code = best_code;
    *selected_delta = best_delta;
}

const char * ggml_rocmfp4_v2_f1_status_name(ggml_rocmfp4_v2_f1_status status) {
    switch (status) {
        case GGML_ROCMFP4_V2_F1_OK:               return "ok";
        case GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT: return "invalid_argument";
        case GGML_ROCMFP4_V2_F1_INVALID_FORMAT:   return "invalid_format";
        case GGML_ROCMFP4_V2_F1_INVALID_LENGTH:   return "invalid_length";
        case GGML_ROCMFP4_V2_F1_OVERFLOW:         return "overflow";
        case GGML_ROCMFP4_V2_F1_INVALID_METADATA: return "invalid_metadata";
        case GGML_ROCMFP4_V2_F1_INVALID_CODE:     return "invalid_code";
        case GGML_ROCMFP4_V2_F1_NONFINITE_SOURCE: return "nonfinite_source";
        case GGML_ROCMFP4_V2_F1_MISALIGNED:       return "misaligned";
        case GGML_ROCMFP4_V2_F1_OVERLAP:          return "overlap";
    }
    return "unknown";
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_format_from_ggml_type(enum ggml_type type, ggml_rocmfp4_v2_f1_format * format) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for((ggml_rocmfp4_v2_f1_format) type);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (format == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT;
    }
    *format = descriptor->format;
    return GGML_ROCMFP4_V2_F1_OK;
}

const char * ggml_rocmfp4_v2_f1_format_name(ggml_rocmfp4_v2_f1_format format) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    return descriptor == NULL ? NULL : descriptor->name;
}

size_t ggml_rocmfp4_v2_f1_block_bytes(ggml_rocmfp4_v2_f1_format format) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    return descriptor == NULL ? 0 : descriptor->block_bytes;
}

size_t ggml_rocmfp4_v2_f1_group_count(ggml_rocmfp4_v2_f1_format format) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    return descriptor == NULL ? 0 : descriptor->groups;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_row_size(ggml_rocmfp4_v2_f1_format format, int64_t logical_weights, size_t * row_bytes) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (row_bytes == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT;
    }
    if (logical_weights < 0 || logical_weights % GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS != 0) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    const uint64_t blocks = (uint64_t) logical_weights/GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
    if (blocks > SIZE_MAX/descriptor->block_bytes) {
        return GGML_ROCMFP4_V2_F1_OVERFLOW;
    }
    *row_bytes = (size_t) blocks*descriptor->block_bytes;
    return GGML_ROCMFP4_V2_F1_OK;
}

bool ggml_rocmfp4_v2_f1_metadata_is_valid(ggml_rocmfp4_v2_f1_format format, uint8_t metadata) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return false;
    }
    return descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4 || (metadata != UINT8_C(0x7f) && metadata != UINT8_C(0xff));
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_scale_to_f32(ggml_rocmfp4_v2_f1_format format, uint8_t metadata, float * scale, uint8_t * mode) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (scale == NULL || mode == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT;
    }
    if (!ggml_rocmfp4_v2_f1_metadata_is_valid(format, metadata)) {
        return GGML_ROCMFP4_V2_F1_INVALID_METADATA;
    }
    const float decoded_scale = ggml_rocmfp4_v2_f1_decode_scale(descriptor, metadata);
    const uint8_t decoded_mode = descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4 ? 0 : metadata >> 7;
    *scale = decoded_scale;
    *mode = decoded_mode;
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_codebook_value(ggml_rocmfp4_v2_f1_format format, uint8_t metadata, uint8_t code, int8_t * value) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (value == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT;
    }
    if (!ggml_rocmfp4_v2_f1_metadata_is_valid(format, metadata)) {
        return GGML_ROCMFP4_V2_F1_INVALID_METADATA;
    }
    if (code > 15) {
        return GGML_ROCMFP4_V2_F1_INVALID_CODE;
    }
    *value = ggml_rocmfp4_v2_f1_codebook(descriptor, metadata)[code];
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_pack_codes(ggml_rocmfp4_v2_f1_format format, const uint8_t * codes, size_t code_count, const uint8_t * metadata, size_t metadata_count, void * destination, size_t destination_bytes) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (code_count != GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS || metadata_count != descriptor->groups || destination_bytes != descriptor->block_bytes) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    ggml_rocmfp4_v2_f1_span code_span;
    ggml_rocmfp4_v2_f1_span metadata_span;
    ggml_rocmfp4_v2_f1_span destination_span;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_make_span(codes, code_count, false, &code_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(metadata, metadata_count, false, &metadata_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(destination, destination_bytes, false, &destination_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (ggml_rocmfp4_v2_f1_spans_overlap(code_span, destination_span) || ggml_rocmfp4_v2_f1_spans_overlap(metadata_span, destination_span)) {
        return GGML_ROCMFP4_V2_F1_OVERLAP;
    }
    for (size_t index = 0; index < code_count; ++index) {
        if (codes[index] > 15) {
            return GGML_ROCMFP4_V2_F1_INVALID_CODE;
        }
    }
    for (size_t index = 0; index < metadata_count; ++index) {
        if (!ggml_rocmfp4_v2_f1_metadata_is_valid(format, metadata[index])) {
            return GGML_ROCMFP4_V2_F1_INVALID_METADATA;
        }
    }
    uint8_t temporary[GGML_ROCMFP4_V2_F1_FAST_BLOCK_BYTES] = {0};
    for (size_t index = 0; index < GGML_ROCMFP4_V2_F1_CODE_BYTES; ++index) {
        temporary[index] = codes[index] | (uint8_t) (codes[index + GGML_ROCMFP4_V2_F1_CODE_BYTES] << 4);
    }
    memcpy(temporary + GGML_ROCMFP4_V2_F1_CODE_BYTES, metadata, metadata_count);
    memcpy(destination, temporary, destination_bytes);
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_unpack_codes(ggml_rocmfp4_v2_f1_format format, const void * source, size_t source_bytes, uint8_t * codes, size_t code_count, uint8_t * metadata, size_t metadata_count) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (source_bytes != descriptor->block_bytes || code_count != GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS || metadata_count != descriptor->groups) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    ggml_rocmfp4_v2_f1_span source_span;
    ggml_rocmfp4_v2_f1_span code_span;
    ggml_rocmfp4_v2_f1_span metadata_span;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_make_span(source, source_bytes, false, &source_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(codes, code_count, false, &code_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(metadata, metadata_count, false, &metadata_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (ggml_rocmfp4_v2_f1_spans_overlap(source_span, code_span) || ggml_rocmfp4_v2_f1_spans_overlap(source_span, metadata_span) || ggml_rocmfp4_v2_f1_spans_overlap(code_span, metadata_span)) {
        return GGML_ROCMFP4_V2_F1_OVERLAP;
    }
    const uint8_t * bytes = (const uint8_t *) source;
    for (size_t index = 0; index < metadata_count; ++index) {
        if (!ggml_rocmfp4_v2_f1_metadata_is_valid(format, bytes[GGML_ROCMFP4_V2_F1_CODE_BYTES + index])) {
            return GGML_ROCMFP4_V2_F1_INVALID_METADATA;
        }
    }
    uint8_t temporary_codes[GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS];
    uint8_t temporary_metadata[1];
    for (size_t index = 0; index < GGML_ROCMFP4_V2_F1_CODE_BYTES; ++index) {
        temporary_codes[index] = bytes[index] & UINT8_C(0x0f);
        temporary_codes[index + GGML_ROCMFP4_V2_F1_CODE_BYTES] = bytes[index] >> 4;
    }
    memcpy(temporary_metadata, bytes + GGML_ROCMFP4_V2_F1_CODE_BYTES, metadata_count);
    memcpy(codes, temporary_codes, code_count);
    memcpy(metadata, temporary_metadata, metadata_count);
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_validate_serialized(ggml_rocmfp4_v2_f1_format format, const void * data, size_t data_size) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    if (data_size % descriptor->block_bytes != 0) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    if (data_size == 0) {
        return GGML_ROCMFP4_V2_F1_OK;
    }
    ggml_rocmfp4_v2_f1_span data_span;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_make_span(data, data_size, false, &data_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    const uint8_t * bytes = (const uint8_t *) data;
    const size_t blocks = data_size/descriptor->block_bytes;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t * metadata = bytes + block*descriptor->block_bytes + GGML_ROCMFP4_V2_F1_CODE_BYTES;
        for (size_t group = 0; group < descriptor->groups; ++group) {
            if (!ggml_rocmfp4_v2_f1_metadata_is_valid(format, metadata[group])) {
                return GGML_ROCMFP4_V2_F1_INVALID_METADATA;
            }
        }
    }
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_quantize_row_checked(ggml_rocmfp4_v2_f1_format format, const float * source, size_t source_bytes, void * destination, size_t destination_bytes, int64_t logical_weights) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    size_t required_destination_bytes;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_row_size(format, logical_weights, &required_destination_bytes);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    size_t required_source_bytes;
    status = ggml_rocmfp4_v2_f1_float_bytes(logical_weights, &required_source_bytes);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (source_bytes != required_source_bytes || destination_bytes != required_destination_bytes) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    if (logical_weights == 0) {
        return GGML_ROCMFP4_V2_F1_OK;
    }
    ggml_rocmfp4_v2_f1_span source_span;
    ggml_rocmfp4_v2_f1_span destination_span;
    status = ggml_rocmfp4_v2_f1_make_span(source, source_bytes, true, &source_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(destination, destination_bytes, false, &destination_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (ggml_rocmfp4_v2_f1_spans_overlap(source_span, destination_span)) {
        return GGML_ROCMFP4_V2_F1_OVERLAP;
    }
    for (int64_t index = 0; index < logical_weights; ++index) {
        if (!ggml_rocmfp4_v2_f1_f32_is_finite(source[index])) {
            return GGML_ROCMFP4_V2_F1_NONFINITE_SOURCE;
        }
    }
    uint8_t * output = (uint8_t *) destination;
    const int64_t blocks = logical_weights/GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
    for (int64_t block = 0; block < blocks; ++block) {
        const float * block_source = source + block*GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
        uint8_t selected_codes[GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS];
        uint8_t selected_metadata[2] = {0, 0};
        for (size_t group = 0; group < descriptor->groups; ++group) {
            const size_t group_width = descriptor->groups == 1 ? 32 : 16;
            const size_t group_begin = descriptor->groups == 1 ? 0 : group*16;
            const int mode_count = descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4 ? 1 : 2;
            const int scale_count = descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4 ? 256 : 127;
            bool have_best = false;
            double best_sse = DBL_MAX;
            uint8_t best_codes[GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS];
            uint8_t best_metadata = 0;
            for (int mode = 0; mode < mode_count; ++mode) {
                for (int raw_scale = 0; raw_scale < scale_count; ++raw_scale) {
                    const uint8_t metadata = descriptor->family == GGML_ROCMFP4_V2_F1_FAMILY_UE4M4 ? (uint8_t) raw_scale : (uint8_t) ((mode << 7) | raw_scale);
                    const float scale = ggml_rocmfp4_v2_f1_decode_scale(descriptor, metadata);
                    const int8_t * codebook = ggml_rocmfp4_v2_f1_codebook(descriptor, metadata);
                    uint8_t candidate_codes[GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS];
                    double sse = 0.0;
                    for (size_t index = 0; index < group_width; ++index) {
                        float delta;
                        ggml_rocmfp4_v2_f1_nearest_code(block_source[group_begin + index], scale, codebook, &candidate_codes[index], &delta);
                        const double d = (double) delta;
                        volatile double term = d*d;
                        sse += term;
                    }
                    if (!have_best || sse < best_sse) {
                        have_best = true;
                        best_sse = sse;
                        best_metadata = metadata;
                        memcpy(best_codes, candidate_codes, group_width);
                    }
                }
            }
            selected_metadata[group] = best_metadata;
            memcpy(selected_codes + group_begin, best_codes, group_width);
        }
        uint8_t * wire = output + block*descriptor->block_bytes;
        for (size_t index = 0; index < GGML_ROCMFP4_V2_F1_CODE_BYTES; ++index) {
            wire[index] = selected_codes[index] | (uint8_t) (selected_codes[index + GGML_ROCMFP4_V2_F1_CODE_BYTES] << 4);
        }
        memcpy(wire + GGML_ROCMFP4_V2_F1_CODE_BYTES, selected_metadata, descriptor->groups);
    }
    return GGML_ROCMFP4_V2_F1_OK;
}

ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_dequantize_row_checked(ggml_rocmfp4_v2_f1_format format, const void * source, size_t source_bytes, float * destination, size_t destination_bytes, int64_t logical_weights) {
    const ggml_rocmfp4_v2_f1_descriptor * descriptor = ggml_rocmfp4_v2_f1_descriptor_for(format);
    if (descriptor == NULL) {
        return GGML_ROCMFP4_V2_F1_INVALID_FORMAT;
    }
    size_t required_source_bytes;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_row_size(format, logical_weights, &required_source_bytes);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    size_t required_destination_bytes;
    status = ggml_rocmfp4_v2_f1_float_bytes(logical_weights, &required_destination_bytes);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (source_bytes != required_source_bytes || destination_bytes != required_destination_bytes) {
        return GGML_ROCMFP4_V2_F1_INVALID_LENGTH;
    }
    if (logical_weights == 0) {
        return GGML_ROCMFP4_V2_F1_OK;
    }
    ggml_rocmfp4_v2_f1_span source_span;
    ggml_rocmfp4_v2_f1_span destination_span;
    status = ggml_rocmfp4_v2_f1_make_span(source, source_bytes, false, &source_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    status = ggml_rocmfp4_v2_f1_make_span(destination, destination_bytes, true, &destination_span);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    if (ggml_rocmfp4_v2_f1_spans_overlap(source_span, destination_span)) {
        return GGML_ROCMFP4_V2_F1_OVERLAP;
    }
    status = ggml_rocmfp4_v2_f1_validate_serialized(format, source, source_bytes);
    if (status != GGML_ROCMFP4_V2_F1_OK) return status;
    const uint8_t * input = (const uint8_t *) source;
    const int64_t blocks = logical_weights/GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS;
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * wire = input + block*descriptor->block_bytes;
        for (size_t index = 0; index < GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS; ++index) {
            const uint8_t packed = wire[index % GGML_ROCMFP4_V2_F1_CODE_BYTES];
            const uint8_t code = index < GGML_ROCMFP4_V2_F1_CODE_BYTES ? packed & UINT8_C(0x0f) : packed >> 4;
            const size_t group = descriptor->groups == 1 ? 0 : index/16;
            const uint8_t metadata = wire[GGML_ROCMFP4_V2_F1_CODE_BYTES + group];
            const float scale = ggml_rocmfp4_v2_f1_decode_scale(descriptor, metadata);
            const int8_t * codebook = ggml_rocmfp4_v2_f1_codebook(descriptor, metadata);
            destination[block*GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS + index] = ggml_rocmfp4_v2_f1_round_f32(scale*(float) codebook[code]);
        }
    }
    return GGML_ROCMFP4_V2_F1_OK;
}

static void ggml_rocmfp4_v2_f1_quantize_trait(ggml_rocmfp4_v2_f1_format format, const float * source, void * destination, int64_t logical_weights) {
    size_t source_bytes = 0;
    size_t destination_bytes = 0;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_row_size(format, logical_weights, &destination_bytes);
    if (status == GGML_ROCMFP4_V2_F1_OK) status = ggml_rocmfp4_v2_f1_float_bytes(logical_weights, &source_bytes);
    if (status == GGML_ROCMFP4_V2_F1_OK) status = ggml_rocmfp4_v2_f1_quantize_row_checked(format, source, source_bytes, destination, destination_bytes, logical_weights);
    if (status != GGML_ROCMFP4_V2_F1_OK) {
        GGML_ABORT("%s trait quantize failed: %s", ggml_rocmfp4_v2_f1_format_name(format), ggml_rocmfp4_v2_f1_status_name(status));
    }
}

static void ggml_rocmfp4_v2_f1_dequantize_trait(ggml_rocmfp4_v2_f1_format format, const void * source, float * destination, int64_t logical_weights) {
    size_t source_bytes = 0;
    size_t destination_bytes = 0;
    ggml_rocmfp4_v2_f1_status status = ggml_rocmfp4_v2_f1_row_size(format, logical_weights, &source_bytes);
    if (status == GGML_ROCMFP4_V2_F1_OK) status = ggml_rocmfp4_v2_f1_float_bytes(logical_weights, &destination_bytes);
    if (status == GGML_ROCMFP4_V2_F1_OK) status = ggml_rocmfp4_v2_f1_dequantize_row_checked(format, source, source_bytes, destination, destination_bytes, logical_weights);
    if (status != GGML_ROCMFP4_V2_F1_OK) {
        GGML_ABORT("%s trait dequantize failed: %s", ggml_rocmfp4_v2_f1_format_name(format), ggml_rocmfp4_v2_f1_status_name(status));
    }
}

#define GGML_ROCMFP4_V2_F1_DEFINE_TRAITS(suffix, format_value) \
    void ggml_rocmfp4_v2_f1_quantize_##suffix##_ref(const float * source, void * destination, int64_t logical_weights) { \
        ggml_rocmfp4_v2_f1_quantize_trait(format_value, source, destination, logical_weights); \
    } \
    void ggml_rocmfp4_v2_f1_dequantize_##suffix(const void * source, float * destination, int64_t logical_weights) { \
        ggml_rocmfp4_v2_f1_dequantize_trait(format_value, source, destination, logical_weights); \
    }

GGML_ROCMFP4_V2_F1_DEFINE_TRAITS(q4_rz5_fast, GGML_ROCMFP4_V2_F1_Q4_RZ5_FAST)
GGML_ROCMFP4_V2_F1_DEFINE_TRAITS(q4_ue4m4_fast, GGML_ROCMFP4_V2_F1_Q4_UE4M4_FAST)
