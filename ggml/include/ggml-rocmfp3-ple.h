#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QK_Q3_PLE_UE4M4_G16 32
#define QK_Q3_PLE_K160_UE4M4 160
#define QK_Q3_PLE_K160_RZ_S3 160

enum ggml_rocmfp3_ple_status {
    GGML_ROCMFP3_PLE_OK               =   0,
    GGML_ROCMFP3_PLE_INVALID_ARGUMENT =  -1,
    GGML_ROCMFP3_PLE_SIZE_MISMATCH    =  -2,
    GGML_ROCMFP3_PLE_INVALID_CODE     =  -3,
    GGML_ROCMFP3_PLE_NONFINITE        =  -4,
    GGML_ROCMFP3_PLE_INVALID_MANIFEST =  -5,
    GGML_ROCMFP3_PLE_INVALID_PAGE     =  -6,
    GGML_ROCMFP3_PLE_HASH_MISMATCH    =  -7,
    GGML_ROCMFP3_PLE_BINDING_MISMATCH =  -8,
    GGML_ROCMFP3_PLE_CAPACITY         =  -9,
    GGML_ROCMFP3_PLE_INVALID_ROW      = -10,
    GGML_ROCMFP3_PLE_INVALID_PLAN     = -11,
};

#define GGML_ROCMFP3_PLE_BUNDLE_VERSION       1u
#define GGML_ROCMFP3_PLE_SHA256_BYTES        32u
#define GGML_ROCMFP3_PLE_PAGE_BYTES        4096u
#define GGML_ROCMFP3_PLE_PAGE_DATA_BYTES   4000u
#define GGML_ROCMFP3_PLE_PAGE_TRAILER_BYTES  96u
#define GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE  57u
#define GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES 3990u
#define GGML_ROCMFP3_PLE_EMPTY_PAGE UINT64_MAX

#define GGML_ROCMFP3_PLE_INTEGRITY_SHA256_BUNDLE_V1       1u
#define GGML_ROCMFP3_PLE_CACHE_EMPTY_FIRST_RR_FIXTURE_V1  1u

#define GGML_ROCMFP3_PLE_OP_SERIALIZE      (UINT64_C(1) << 0)
#define GGML_ROCMFP3_PLE_OP_CPU_GET_ROWS   (UINT64_C(1) << 1)
#define GGML_ROCMFP3_PLE_OP_HIP_GET_ROWS   (UINT64_C(1) << 2)
#define GGML_ROCMFP3_PLE_OP_PAGE_CODEC     (UINT64_C(1) << 3)
#define GGML_ROCMFP3_PLE_OP_ROW_PLAN       (UINT64_C(1) << 4)
#define GGML_ROCMFP3_PLE_OP_CACHE_PLAN     (UINT64_C(1) << 5)
#define GGML_ROCMFP3_PLE_OP_LAYOUT_COPY    (UINT64_C(1) << 6)
#define GGML_ROCMFP3_PLE_OP_PAGING_RUNTIME (UINT64_C(1) << 7)
#define GGML_ROCMFP3_PLE_OP_SERVING        (UINT64_C(1) << 8)
#define GGML_ROCMFP3_PLE_OP_QUALITY        (UINT64_C(1) << 9)
#define GGML_ROCMFP3_PLE_OP_PERFORMANCE    (UINT64_C(1) << 10)
#define GGML_ROCMFP3_PLE_OP_ALL            ((UINT64_C(1) << 11) - 1)

enum ggml_rocmfp3_ple_layout {
    GGML_ROCMFP3_PLE_LAYOUT_JOINED   = 1,
    GGML_ROCMFP3_PLE_LAYOUT_PER_HEAD = 2,
};

enum ggml_rocmfp3_ple_operation_state {
    GGML_ROCMFP3_PLE_OPERATION_CLOSED    = 0,
    GGML_ROCMFP3_PLE_OPERATION_AVAILABLE = 1,
    GGML_ROCMFP3_PLE_OPERATION_QUALIFIED = 2,
};

typedef struct {
    uint32_t version;
    uint32_t wire_type;
    uint32_t row_width;
    uint32_t row_bytes;
    uint64_t row_count;
    uint32_t head_count;
    uint32_t layout;
    uint32_t page_bytes;
    uint32_t page_trailer_bytes;
    uint32_t rows_per_page;
    uint32_t integrity_policy;
    uint32_t cache_policy;
    uint32_t has_mtp;
    uint64_t page_count;
    uint64_t cache_slot_count;
    uint64_t host_cache_bytes;
    uint64_t device_cache_bytes;
    uint64_t available_ops;
    uint64_t qualified_ops;
    uint8_t bundle_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t logical_name_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t descriptor_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t target_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t mtp_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t runtime_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t payload_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t source_manifest_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
    uint8_t producer_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
} ggml_rocmfp3_ple_bundle_v1;

typedef struct {
    uint64_t page_index;
    uint64_t first_row;
    uint16_t valid_rows;
    uint8_t page_sha256[GGML_ROCMFP3_PLE_SHA256_BYTES];
} ggml_rocmfp3_ple_page_info;

typedef struct {
    uint8_t qs[12];
    uint8_t scales[2];
} block_q3_ple_ue4m4_g16;

typedef struct {
    uint8_t qs[60];
    uint8_t scales[10];
} block_q3_ple_k160_ue4m4;

typedef struct {
    uint8_t qs[60];
    uint8_t scales[10];
} block_q3_ple_k160_rz_s3;

#if defined(__cplusplus)
static_assert(sizeof(block_q3_ple_ue4m4_g16) == 14, "wrong Q3 PLE G16 block size");
static_assert(sizeof(block_q3_ple_k160_ue4m4) == 70, "wrong Q3 PLE K160 block size");
static_assert(sizeof(block_q3_ple_k160_rz_s3) == 70, "wrong Q3 PLE RZ-S3 block size");
#else
_Static_assert(sizeof(block_q3_ple_ue4m4_g16) == 14, "wrong Q3 PLE G16 block size");
_Static_assert(sizeof(block_q3_ple_k160_ue4m4) == 70, "wrong Q3 PLE K160 block size");
_Static_assert(sizeof(block_q3_ple_k160_rz_s3) == 70, "wrong Q3 PLE RZ-S3 block size");
#endif

GGML_API bool  ggml_rocmfp3_ple_validate_row_width(enum ggml_type type, int64_t width);
GGML_API float ggml_rocmfp3_ple_ue4m4_decode(uint8_t metadata);
GGML_API int   ggml_rocmfp3_ple_ue4m3_decode(uint8_t raw, float * value);

GGML_API int ggml_rocmfp3_ple_page_count(uint64_t row_count, uint64_t * page_count);
GGML_API int ggml_rocmfp3_ple_bundle_validate(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count);
GGML_API int ggml_rocmfp3_ple_descriptor_sha256(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        uint8_t digest[GGML_ROCMFP3_PLE_SHA256_BYTES]);
GGML_API int ggml_rocmfp3_ple_payload_validate(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint8_t * rows,
        size_t rows_size);
GGML_API int ggml_rocmfp3_ple_bundle_operation_state(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t operation);

GGML_API int ggml_rocmfp3_ple_encode_page(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        const uint8_t * rows,
        size_t rows_size,
        uint8_t * page,
        size_t page_size);
GGML_API int ggml_rocmfp3_ple_decode_page(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        uint64_t page_index,
        const uint8_t * page,
        size_t page_size,
        uint8_t * rows,
        size_t rows_size,
        ggml_rocmfp3_ple_page_info * info);

// Non-empty input, scratch, output, and result ranges must be pairwise non-overlapping.
GGML_API int ggml_rocmfp3_ple_plan_rows(
        const int64_t * rows,
        size_t request_count,
        uint64_t row_count,
        uint64_t * scratch_pages,
        size_t scratch_capacity,
        uint64_t * unique_pages,
        uint32_t * request_page_indices,
        uint16_t * request_row_offsets,
        size_t output_capacity,
        size_t * unique_count);
// Non-empty input, output, and result ranges must be pairwise non-overlapping.
GGML_API int ggml_rocmfp3_ple_plan_cache(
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
        uint32_t * new_replacement_cursor);

// Joined and per-head payload ranges must not overlap; per-head ranges must be pairwise disjoint.
GGML_API int ggml_rocmfp3_ple_split_heads(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        const uint8_t * joined,
        size_t joined_size,
        uint8_t * const * heads,
        const size_t * head_sizes);
GGML_API int ggml_rocmfp3_ple_join_heads(
        const ggml_rocmfp3_ple_bundle_v1 * bundle,
        const uint64_t * head_offsets,
        const uint64_t * head_row_counts,
        size_t head_array_count,
        const uint8_t * const * heads,
        const size_t * head_sizes,
        uint8_t * joined,
        size_t joined_size);

GGML_API int ggml_rocmfp3_ple_code_payload_size(size_t code_count, size_t * payload_size);

GGML_API int ggml_rocmfp3_ple_pack_codes3(
        const uint8_t * codes, size_t code_count,
              uint8_t * payload, size_t payload_size);

GGML_API int ggml_rocmfp3_ple_unpack_codes3(
        const uint8_t * payload, size_t payload_size,
              uint8_t * codes, size_t code_count);

GGML_API int ggml_rocmfp3_ple_quantize_qk32(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size);

GGML_API int ggml_rocmfp3_ple_dequantize_qk32(
        const void * src, size_t src_size,
             float * dst, size_t dst_count);

GGML_API int ggml_rocmfp3_ple_quantize_k160(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size);

GGML_API int ggml_rocmfp3_ple_dequantize_k160(
        const void * src, size_t src_size,
             float * dst, size_t dst_count);
GGML_API int ggml_rocmfp3_ple_quantize_k160_rz_s3(
        const float * src, size_t src_count,
              void  * dst, size_t dst_size);

GGML_API int ggml_rocmfp3_ple_dequantize_k160_rz_s3(
        const void * src, size_t src_size,
             float * dst, size_t dst_count);

GGML_API void quantize_row_q3_ple_ue4m4_g16_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_ue4m4_g16 * GGML_RESTRICT dst,
        int64_t k);

GGML_API void dequantize_row_q3_ple_ue4m4_g16(
        const block_q3_ple_ue4m4_g16 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k);

GGML_API void quantize_row_q3_ple_k160_ue4m4_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_k160_ue4m4 * GGML_RESTRICT dst,
        int64_t k);

GGML_API void dequantize_row_q3_ple_k160_ue4m4(
        const block_q3_ple_k160_ue4m4 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k);

GGML_API void quantize_row_q3_ple_k160_rz_s3_ref(
        const float * GGML_RESTRICT src,
        block_q3_ple_k160_rz_s3 * GGML_RESTRICT dst,
        int64_t k);

GGML_API void dequantize_row_q3_ple_k160_rz_s3(
        const block_q3_ple_k160_rz_s3 * GGML_RESTRICT src,
        float * GGML_RESTRICT dst,
        int64_t k);

GGML_API size_t ggml_rocmfp3_ple_quantize_rows(
        enum ggml_type type,
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row);

#ifdef __cplusplus
}
#endif
