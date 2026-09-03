#include "ggml-rocmfp3-ple.h"
#include "ggml-rocmfp4-v2-f1.h"
#include "ggml-quants.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static int checks = 0;

#define CHECK(expr) do { \
    ++checks; \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return false; \
    } \
} while (0)

struct q4_case {
    ggml_type type;
    ggml_rocmfp4_v2_f1_format format;
    const char * name;
};

static const q4_case q4_cases[] = {
    { GGML_TYPE_Q4_RZ5_FAST,   GGML_ROCMFP4_V2_F1_Q4_RZ5_FAST,   "q4_rz5_fast" },
    { GGML_TYPE_Q4_UE4M4_FAST, GGML_ROCMFP4_V2_F1_Q4_UE4M4_FAST, "q4_ue4m4_fast" },
};

static float f32_from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static_assert(GGML_TYPE_Q4_RZ5_FAST == 69, "Task 12 RZ5 wire ID drift");
static_assert(GGML_TYPE_Q4_UE4M4_FAST == 71, "Task 12 UE4M4 wire ID drift");
static_assert(GGML_TYPE_Q3_PLE_K160_RZ_S3 == 111, "Task 9 PLE wire ID drift");
static_assert(GGML_TYPE_COUNT == 112, "Task 12 type-count drift");

static void fill_source(std::vector<float> & source, float phase) {
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = 0.25f*std::sin((float) i*0.17f + phase) + 0.01f*(float) ((int) (i % 23) - 11);
    }
}

static bool test_q4_multirow_and_checked_parity() {
    constexpr int64_t nrows = 3;
    constexpr int64_t n_per_row = 256;
    constexpr int64_t logical_weights = nrows*n_per_row;
    std::vector<float> source(logical_weights);
    fill_source(source, 0.125f);

    for (const q4_case & item : q4_cases) {
        CHECK(std::strcmp(ggml_type_name(item.type), item.name) == 0);
        CHECK(ggml_blck_size(item.type) == 32);
        CHECK(ggml_type_size(item.type) == 17);
        const size_t row_size = ggml_row_size(item.type, n_per_row);
        const size_t expected = nrows*row_size;
        CHECK(row_size == 136);

        const ggml_type_traits * traits = ggml_get_type_traits(item.type);
        CHECK(traits != nullptr);
        CHECK(traits->from_float_ref != nullptr);
        CHECK(traits->to_float != nullptr);

        std::vector<uint8_t> chunk(expected, 0);
        std::vector<uint8_t> repeated(expected, 0);
        std::vector<uint8_t> checked(expected, 0);
        CHECK(ggml_quantize_chunk(item.type, source.data(), chunk.data(), 0, nrows, n_per_row, nullptr) == expected);
        CHECK(ggml_quantize_chunk(item.type, source.data(), repeated.data(), 0, nrows, n_per_row, nullptr) == expected);
        CHECK(chunk == repeated);
        CHECK(ggml_rocmfp4_v2_f1_quantize_row_checked(
                item.format,
                source.data(), source.size()*sizeof(float),
                checked.data(), checked.size(),
                logical_weights) == GGML_ROCMFP4_V2_F1_OK);
        CHECK(chunk == checked);
        CHECK(ggml_validate_row_data(item.type, chunk.data(), chunk.size()));

        std::vector<uint8_t> offset(4*row_size, UINT8_C(0xa5));
        std::vector<uint8_t> direct(2*row_size, 0);
        CHECK(ggml_quantize_chunk(item.type, source.data(), offset.data(), n_per_row, 2, n_per_row, nullptr) == 2*row_size);
        CHECK(ggml_rocmfp4_v2_f1_quantize_row_checked(
                item.format,
                source.data() + n_per_row, 2*n_per_row*sizeof(float),
                direct.data(), direct.size(),
                2*n_per_row) == GGML_ROCMFP4_V2_F1_OK);
        CHECK(std::memcmp(offset.data() + row_size, direct.data(), direct.size()) == 0);
        for (size_t i = 0; i < row_size; ++i) CHECK(offset[i] == UINT8_C(0xa5));
        for (size_t i = 3*row_size; i < offset.size(); ++i) CHECK(offset[i] == UINT8_C(0xa5));

        std::vector<float> malformed = source;
        malformed[17] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> atomic(expected, UINT8_C(0x5a));
        const std::vector<uint8_t> before = atomic;
        CHECK(ggml_rocmfp4_v2_f1_quantize_row_checked(
                item.format,
                malformed.data(), malformed.size()*sizeof(float),
                atomic.data(), atomic.size(),
                logical_weights) == GGML_ROCMFP4_V2_F1_NONFINITE_SOURCE);
        CHECK(atomic == before);
    }
    return true;
}

static bool test_q4_external_golden_wires() {
    static const uint32_t input_bits[32] = {
        UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000),
        UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
        UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000),
        UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
        UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000),
        UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
        UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000),
        UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
    };
    static const uint8_t common_codes[16] = {
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x00, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    };
    float input[32];
    for (size_t i = 0; i < 32; ++i) input[i] = f32_from_bits(input_bits[i]);

    for (const q4_case & item : q4_cases) {
        uint8_t expected[17];
        std::memcpy(expected, common_codes, sizeof(common_codes));
        expected[16] = item.type == GGML_TYPE_Q4_RZ5_FAST ? UINT8_C(0x18) : UINT8_C(0x30);
        uint8_t checked[17] = {};
        uint8_t chunk[17] = {};
        CHECK(ggml_rocmfp4_v2_f1_quantize_row_checked(
                item.format, input, sizeof(input), checked, sizeof(checked), 32) == GGML_ROCMFP4_V2_F1_OK);
        CHECK(std::memcmp(checked, expected, sizeof(expected)) == 0);
        CHECK(ggml_quantize_chunk(item.type, input, chunk, 0, 1, 32, nullptr) == sizeof(chunk));
        CHECK(std::memcmp(chunk, expected, sizeof(expected)) == 0);
    }
    return true;
}

static bool test_inherited_ple_multirow_producer() {
    constexpr ggml_type type = GGML_TYPE_Q3_PLE_K160_RZ_S3;
    constexpr int64_t nrows = 3;
    constexpr int64_t n_per_row = 160;
    constexpr int64_t logical_weights = nrows*n_per_row;
    std::vector<float> source(logical_weights);
    fill_source(source, 0.75f);

    CHECK(std::strcmp(ggml_type_name(type), "q3_ple_k160_rz_s3") == 0);
    CHECK(ggml_blck_size(type) == 160);
    CHECK(ggml_type_size(type) == 70);
    const size_t row_size = ggml_row_size(type, n_per_row);
    const size_t expected = nrows*row_size;
    CHECK(row_size == 70);

    std::vector<uint8_t> chunk(expected, 0);
    std::vector<uint8_t> repeated(expected, 0);
    std::vector<uint8_t> direct(expected, 0);
    CHECK(ggml_quantize_chunk(type, source.data(), chunk.data(), 0, nrows, n_per_row, nullptr) == expected);
    CHECK(ggml_quantize_chunk(type, source.data(), repeated.data(), 0, nrows, n_per_row, nullptr) == expected);
    CHECK(chunk == repeated);
    CHECK(ggml_rocmfp3_ple_quantize_rows(type, source.data(), direct.data(), nrows, n_per_row) == expected);
    CHECK(chunk == direct);
    CHECK(ggml_validate_row_data(type, chunk.data(), chunk.size()));
    std::vector<uint8_t> malformed = chunk;
    malformed[60] = UINT8_C(0x7f);
    CHECK(!ggml_validate_row_data(type, malformed.data(), malformed.size()));
    return true;
}

int main() {
    if (!test_q4_multirow_and_checked_parity() ||
            !test_q4_external_golden_wires() ||
            !test_inherited_ple_multirow_producer()) {
        return 1;
    }
    std::printf("PASS task12_private_producer_multirow types=69,71,111 rows=3 checks=%d\n", checks);
    return 0;
}
