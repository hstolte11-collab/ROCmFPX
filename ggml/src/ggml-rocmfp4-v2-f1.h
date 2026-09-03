#ifndef GGML_ROCMFP4_V2_F1_H
#define GGML_ROCMFP4_V2_F1_H

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_ROCMFP4_V2_F1_BLOCK_WEIGHTS 32
#define GGML_ROCMFP4_V2_F1_CODE_BYTES 16
#define GGML_ROCMFP4_V2_F1_FAST_BLOCK_BYTES 17

typedef enum {
    GGML_ROCMFP4_V2_F1_INVALID_FORMAT_VALUE = -1,
    GGML_ROCMFP4_V2_F1_Q4_RZ5_FAST = GGML_TYPE_Q4_RZ5_FAST,
    GGML_ROCMFP4_V2_F1_Q4_UE4M4_FAST = GGML_TYPE_Q4_UE4M4_FAST,
} ggml_rocmfp4_v2_f1_format;

typedef enum {
    GGML_ROCMFP4_V2_F1_OK = 0,
    GGML_ROCMFP4_V2_F1_INVALID_ARGUMENT,
    GGML_ROCMFP4_V2_F1_INVALID_FORMAT,
    GGML_ROCMFP4_V2_F1_INVALID_LENGTH,
    GGML_ROCMFP4_V2_F1_OVERFLOW,
    GGML_ROCMFP4_V2_F1_INVALID_METADATA,
    GGML_ROCMFP4_V2_F1_INVALID_CODE,
    GGML_ROCMFP4_V2_F1_NONFINITE_SOURCE,
    GGML_ROCMFP4_V2_F1_MISALIGNED,
    GGML_ROCMFP4_V2_F1_OVERLAP,
} ggml_rocmfp4_v2_f1_status;

typedef struct {
    uint8_t codes[GGML_ROCMFP4_V2_F1_CODE_BYTES];
    uint8_t metadata;
} ggml_rocmfp4_v2_f1_fast_block;

const char * ggml_rocmfp4_v2_f1_status_name(ggml_rocmfp4_v2_f1_status status);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_format_from_ggml_type(enum ggml_type type, ggml_rocmfp4_v2_f1_format * format);
const char * ggml_rocmfp4_v2_f1_format_name(ggml_rocmfp4_v2_f1_format format);
size_t ggml_rocmfp4_v2_f1_block_bytes(ggml_rocmfp4_v2_f1_format format);
size_t ggml_rocmfp4_v2_f1_group_count(ggml_rocmfp4_v2_f1_format format);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_row_size(ggml_rocmfp4_v2_f1_format format, int64_t logical_weights, size_t * row_bytes);
bool ggml_rocmfp4_v2_f1_metadata_is_valid(ggml_rocmfp4_v2_f1_format format, uint8_t metadata);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_scale_to_f32(ggml_rocmfp4_v2_f1_format format, uint8_t metadata, float * scale, uint8_t * mode);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_codebook_value(ggml_rocmfp4_v2_f1_format format, uint8_t metadata, uint8_t code, int8_t * value);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_pack_codes(ggml_rocmfp4_v2_f1_format format, const uint8_t * codes, size_t code_count, const uint8_t * metadata, size_t metadata_count, void * destination, size_t destination_bytes);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_unpack_codes(ggml_rocmfp4_v2_f1_format format, const void * source, size_t source_bytes, uint8_t * codes, size_t code_count, uint8_t * metadata, size_t metadata_count);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_validate_serialized(ggml_rocmfp4_v2_f1_format format, const void * data, size_t data_size);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_quantize_row_checked(ggml_rocmfp4_v2_f1_format format, const float * source, size_t source_bytes, void * destination, size_t destination_bytes, int64_t logical_weights);
ggml_rocmfp4_v2_f1_status ggml_rocmfp4_v2_f1_dequantize_row_checked(ggml_rocmfp4_v2_f1_format format, const void * source, size_t source_bytes, float * destination, size_t destination_bytes, int64_t logical_weights);

void ggml_rocmfp4_v2_f1_quantize_q4_rz5_fast_ref(const float * source, void * destination, int64_t logical_weights);
void ggml_rocmfp4_v2_f1_dequantize_q4_rz5_fast(const void * source, float * destination, int64_t logical_weights);
void ggml_rocmfp4_v2_f1_quantize_q4_ue4m4_fast_ref(const float * source, void * destination, int64_t logical_weights);
void ggml_rocmfp4_v2_f1_dequantize_q4_ue4m4_fast(const void * source, float * destination, int64_t logical_weights);

#ifdef __cplusplus
}
#endif

#endif
