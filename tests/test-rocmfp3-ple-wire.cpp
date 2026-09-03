#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rocmfp3-ple.h"
#include "../ggml/src/ggml-cuda/rocmfp3-ple.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; } } while (0)

static std::vector<uint8_t> from_hex(const char * text) {
    const std::string hex(text);
    std::vector<uint8_t> out;
    if (hex.size() % 2 != 0) {
        std::abort();
    }
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        out.push_back((uint8_t) std::stoul(hex.substr(i, 2), nullptr, 16));
    }
    return out;
}

static bool same_f32(float a, float b) {
    uint32_t ua;
    uint32_t ub;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static std::array<float, 32> fixture32() {
    std::array<float, 32> values{};
    for (int i = 0; i < 32; ++i) {
        values[i] = (float) (((i % 11) - 5) * 0.1875 + i * 0.00390625);
    }
    return values;
}

static std::array<float, 160> fixture160() {
    std::array<float, 160> values{};
    for (int i = 0; i < 160; ++i) {
        values[i] = (float) (((i % 11) - 5) * 0.1875 + i * 0.00390625);
    }
    return values;
}

static int test_registry_and_geometry() {
    CHECK(GGML_TYPE_Q3_PLE_UE4M4_G16 == 109);
    CHECK(GGML_TYPE_Q3_PLE_K160_UE4M4 == 110);
    CHECK(GGML_TYPE_COUNT == 112);
    CHECK(sizeof(block_q3_ple_ue4m4_g16) == 14);
    CHECK(sizeof(block_q3_ple_k160_ue4m4) == 70);
    CHECK(std::strcmp(ggml_type_name(GGML_TYPE_Q3_PLE_UE4M4_G16), "q3_ple_ue4m4_g16") == 0);
    CHECK(std::strcmp(ggml_type_name(GGML_TYPE_Q3_PLE_K160_UE4M4), "q3_ple_k160_ue4m4") == 0);
    CHECK(ggml_blck_size(GGML_TYPE_Q3_PLE_UE4M4_G16) == 32);
    CHECK(ggml_blck_size(GGML_TYPE_Q3_PLE_K160_UE4M4) == 160);
    CHECK(ggml_type_size(GGML_TYPE_Q3_PLE_UE4M4_G16) == 14);
    CHECK(ggml_type_size(GGML_TYPE_Q3_PLE_K160_UE4M4) == 70);
    CHECK(ggml_is_quantized(GGML_TYPE_Q3_PLE_UE4M4_G16));
    CHECK(ggml_is_quantized(GGML_TYPE_Q3_PLE_K160_UE4M4));
    CHECK(ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_UE4M4_G16, 32));
    CHECK(ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_UE4M4_G16, 64));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_UE4M4_G16, 0));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_UE4M4_G16, 31));
    CHECK(ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_UE4M4, 160));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_UE4M4, 32));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_UE4M4, 320));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_F32, 160));

    const ggml_type_traits_cpu * cpu32 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_PLE_UE4M4_G16);
    const ggml_type_traits_cpu * cpu160 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_PLE_K160_UE4M4);
    CHECK(cpu32->from_float == nullptr && cpu32->vec_dot == nullptr);
    CHECK(cpu160->from_float == nullptr && cpu160->vec_dot == nullptr);
    return 0;
}

static int test_ue4m4_grid_and_code_packing() {
    CHECK(same_f32(ggml_rocmfp3_ple_ue4m4_decode(0x00), 0.0f));
    CHECK(same_f32(ggml_rocmfp3_ple_ue4m4_decode(0x01), std::ldexp(1.0f, -11)));
    CHECK(same_f32(ggml_rocmfp3_ple_ue4m4_decode(0x0f), std::ldexp(15.0f, -11)));
    CHECK(same_f32(ggml_rocmfp3_ple_ue4m4_decode(0x10), std::ldexp(16.0f, -11)));
    CHECK(same_f32(ggml_rocmfp3_ple_ue4m4_decode(0xff), 248.0f));

    std::array<uint8_t, 32> codes{};
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = (uint8_t) (i % 8);
    }
    std::array<uint8_t, 12> packed{};
    std::array<uint8_t, 32> unpacked{};
    CHECK(ggml_rocmfp3_ple_pack_codes3(codes.data(), codes.size(), packed.data(), packed.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_unpack_codes3(packed.data(), packed.size(), unpacked.data(), unpacked.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(codes == unpacked);
    codes[31] = 8;
    CHECK(ggml_rocmfp3_ple_pack_codes3(codes.data(), codes.size(), packed.data(), packed.size()) == GGML_ROCMFP3_PLE_INVALID_CODE);
    CHECK(ggml_rocmfp3_ple_pack_codes3(nullptr, 32, packed.data(), packed.size()) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(ggml_rocmfp3_ple_pack_codes3(unpacked.data(), 31, packed.data(), packed.size()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_unpack_codes3(packed.data(), 11, unpacked.data(), unpacked.size()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);

    size_t payload_size = 99;
    CHECK(ggml_rocmfp3_ple_code_payload_size(32, &payload_size) == GGML_ROCMFP3_PLE_OK && payload_size == 12);
    CHECK(ggml_rocmfp3_ple_code_payload_size(160, &payload_size) == GGML_ROCMFP3_PLE_OK && payload_size == 60);
    const size_t max_multiple_of_8 = std::numeric_limits<size_t>::max() & ~size_t(7);
    CHECK(ggml_rocmfp3_ple_code_payload_size(max_multiple_of_8, &payload_size) == GGML_ROCMFP3_PLE_OK);
    CHECK(max_multiple_of_8 / 8 <= std::numeric_limits<size_t>::max() / 3);
    CHECK(payload_size == (max_multiple_of_8 / 8) * 3);
    CHECK(ggml_rocmfp3_ple_code_payload_size(31, &payload_size) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_code_payload_size(32, nullptr) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(ggml_rocmfp3_ple_pack_codes3(codes.data(), max_multiple_of_8, packed.data(), 0) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    return 0;
}

static int test_device_decode_contract() {
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_UE4M4_G16, 32) == GGML_CUDA_Q3_PLE_GET_ROWS_QK32);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_UE4M4_G16, 160) == GGML_CUDA_Q3_PLE_GET_ROWS_QK32);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_UE4M4_G16, 31) == GGML_CUDA_Q3_PLE_GET_ROWS_NONE);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_K160_UE4M4, 160) == GGML_CUDA_Q3_PLE_GET_ROWS_K160);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_K160_UE4M4, 32) == GGML_CUDA_Q3_PLE_GET_ROWS_NONE);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_K160_UE4M4, 320) == GGML_CUDA_Q3_PLE_GET_ROWS_NONE);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_F32, 160) == GGML_CUDA_Q3_PLE_GET_ROWS_NONE);

    for (int metadata = 0; metadata < 256; ++metadata) {
        CHECK(same_f32(ggml_cuda_q3_ple_ue4m4_decode((uint8_t) metadata),
                       ggml_rocmfp3_ple_ue4m4_decode((uint8_t) metadata)));
    }

    const std::array<int, 8> values = { 0, 1, 2, 4, 0, -1, -2, -4 };
    for (int code = 0; code < 8; ++code) {
        CHECK(ggml_cuda_q3_ple_code_value((uint8_t) code) == values[code]);
    }

    const auto input = fixture160();
    std::array<uint8_t, 70> qk32{};
    std::array<uint8_t, 70> k160{};
    std::array<float, 160> qk32_ref{};
    std::array<float, 160> k160_ref{};
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), input.size(), qk32.data(), qk32.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_quantize_k160(input.data(), input.size(), k160.data(), k160.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(qk32.data(), qk32.size(), qk32_ref.data(), qk32_ref.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_dequantize_k160(k160.data(), k160.size(), k160_ref.data(), k160_ref.size()) == GGML_ROCMFP3_PLE_OK);
    for (int i = 0; i < 160; ++i) {
        CHECK(same_f32(ggml_cuda_q3_ple_qk32_value(qk32.data(), i), qk32_ref[i]));
        CHECK(same_f32(ggml_cuda_q3_ple_k160_value(k160.data(), i), k160_ref[i]));
    }
    return 0;
}

static int test_release_fail_closed_dispatch() {
#if !defined(_WIN32)
    auto input = fixture160();
    std::array<uint8_t, 140> wire{};
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        setenv("GGML_NO_BACKTRACE", "1", 1);
        if (std::freopen("/dev/null", "w", stderr) == nullptr) {
            _exit(120);
        }
        (void) ggml_quantize_chunk(GGML_TYPE_Q3_PLE_K160_UE4M4, input.data(), wire.data(), 0, 320, 320, nullptr);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);

    pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        setenv("GGML_NO_BACKTRACE", "1", 1);
        if (std::freopen("/dev/null", "w", stderr) == nullptr) {
            _exit(120);
        }
        ggml_init_params params = {};
        params.mem_size = 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        (void) ggml_new_tensor_1d(ctx, GGML_TYPE_Q3_PLE_K160_UE4M4, 320);
        _exit(0);
    }
    status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
#endif
    return 0;
}

static int test_cpu_rejects_general_matrix_use() {
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 1);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu != nullptr);
    for (ggml_type type : { GGML_TYPE_Q3_PLE_K160_UE4M4, GGML_TYPE_Q3_PLE_K160_RZ_S3 }) {
        ggml_tensor * weights = ggml_new_tensor_2d(ctx, type, 160, 2);
        ggml_tensor * op = ggml_mul_mat(ctx, weights, input);
        CHECK(!ggml_backend_dev_supports_op(cpu, op));
    }
    ggml_free(ctx);
    return 0;
}

static int test_cpu_get_rows() {
    constexpr int width = 160;
    constexpr int source_rows = 4;
    const std::array<int32_t, 6> selected = { 3, 0, 3, 1, 2, 0 };

    for (ggml_type type : { GGML_TYPE_Q3_PLE_UE4M4_G16, GGML_TYPE_Q3_PLE_K160_UE4M4, GGML_TYPE_Q3_PLE_K160_RZ_S3 }) {
        ggml_init_params params = {};
        params.mem_size = 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr);

        ggml_tensor * weights = ggml_new_tensor_2d(ctx, type, width, source_rows);
        ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, selected.size());
        ggml_tensor * output = ggml_get_rows(ctx, weights, rows);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);

        ggml_backend_t backend = ggml_backend_cpu_init();
        CHECK(backend != nullptr);
        CHECK(ggml_backend_supports_op(backend, output));
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buffer != nullptr);

        std::vector<uint8_t> wire(source_rows * 70);
        std::vector<float> reference(source_rows * width);
        for (int row = 0; row < source_rows; ++row) {
            std::array<float, width> values{};
            for (int col = 0; col < width; ++col) {
                values[col] = (float) (((col % 13) - 6) * 0.125 + row * 0.03125 + col * 0.0009765625);
            }
            const int quant_status = type == GGML_TYPE_Q3_PLE_UE4M4_G16
                ? ggml_rocmfp3_ple_quantize_qk32(values.data(), values.size(), wire.data() + row * 70, 70)
                : type == GGML_TYPE_Q3_PLE_K160_UE4M4
                    ? ggml_rocmfp3_ple_quantize_k160(values.data(), values.size(), wire.data() + row * 70, 70)
                    : ggml_rocmfp3_ple_quantize_k160_rz_s3(values.data(), values.size(), wire.data() + row * 70, 70);
            CHECK(quant_status == GGML_ROCMFP3_PLE_OK);
            const int dequant_status = type == GGML_TYPE_Q3_PLE_UE4M4_G16
                ? ggml_rocmfp3_ple_dequantize_qk32(wire.data() + row * 70, 70, reference.data() + row * width, width)
                : type == GGML_TYPE_Q3_PLE_K160_UE4M4
                    ? ggml_rocmfp3_ple_dequantize_k160(wire.data() + row * 70, 70, reference.data() + row * width, width)
                    : ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data() + row * 70, 70, reference.data() + row * width, width);
            CHECK(dequant_status == GGML_ROCMFP3_PLE_OK);
        }

        ggml_backend_tensor_set(weights, wire.data(), 0, wire.size());
        ggml_backend_tensor_set(rows, selected.data(), 0, sizeof(selected));
        CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

        std::vector<float> actual(selected.size() * width);
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        for (size_t row = 0; row < selected.size(); ++row) {
            for (int col = 0; col < width; ++col) {
                CHECK(same_f32(actual[row * width + col], reference[selected[row] * width + col]));
            }
        }

        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
        ggml_free(ctx);
    }
    return 0;
}

static bool text_contains(const char * haystack, const char * needle) {
    return haystack != nullptr && std::strstr(haystack, needle) != nullptr;
}

static bool is_rocm_gpu_device(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
    const char * dev_name = ggml_backend_dev_name(dev);
    const char * description = ggml_backend_dev_description(dev);
    return text_contains(reg_name, "ROCM") || text_contains(reg_name, "HIP") ||
           text_contains(dev_name, "ROCM") || text_contains(dev_name, "HIP") ||
           text_contains(description, "AMD") || text_contains(description, "Radeon");
}

static bool device_supports_ple_get_rows(ggml_backend_dev_t dev, ggml_type type, int64_t width) {
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, type, width, 2);
    ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * output = ggml_get_rows(ctx, weights, rows);
    const bool supported = output->type == GGML_TYPE_F32 && ggml_backend_dev_supports_op(dev, output);
    ggml_free(ctx);
    return supported;
}

static int run_get_rows_case(ggml_backend_t backend, ggml_type type, int64_t heads, int64_t batches) {
    constexpr int64_t width = 160;
    constexpr int64_t source_rows = 9;
    constexpr int64_t selected_rows = 7;

    ggml_init_params params = {};
    params.mem_size = 2 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_tensor * weights = ggml_new_tensor_4d(ctx, type, width, source_rows, heads, batches);
    ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, selected_rows, heads, batches);
    ggml_tensor * output = ggml_get_rows(ctx, weights, rows);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    CHECK(ggml_backend_supports_op(backend, output));

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buffer != nullptr);

    const size_t source_row_count = (size_t) (source_rows * heads * batches);
    const size_t selected_row_count = (size_t) (selected_rows * heads * batches);
    std::vector<uint8_t> wire(source_row_count * 70);
    std::vector<float> reference(source_row_count * width);
    std::vector<int32_t> selected(selected_row_count);
    for (int64_t batch = 0; batch < batches; ++batch) {
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t row = 0; row < source_rows; ++row) {
                const size_t row_index = (size_t) ((batch * heads + head) * source_rows + row);
                std::array<float, width> values{};
                for (int col = 0; col < width; ++col) {
                    values[col] = (float) (((col % 13) - 6) * 0.125 + row * 0.03125 + head * 0.001953125 + batch * 0.000244140625);
                }
                const int quant_status = type == GGML_TYPE_Q3_PLE_UE4M4_G16
                    ? ggml_rocmfp3_ple_quantize_qk32(values.data(), values.size(), wire.data() + row_index * 70, 70)
                    : type == GGML_TYPE_Q3_PLE_K160_UE4M4
                        ? ggml_rocmfp3_ple_quantize_k160(values.data(), values.size(), wire.data() + row_index * 70, 70)
                        : ggml_rocmfp3_ple_quantize_k160_rz_s3(values.data(), values.size(), wire.data() + row_index * 70, 70);
                CHECK(quant_status == GGML_ROCMFP3_PLE_OK);
                const int dequant_status = type == GGML_TYPE_Q3_PLE_UE4M4_G16
                    ? ggml_rocmfp3_ple_dequantize_qk32(wire.data() + row_index * 70, 70, reference.data() + row_index * width, width)
                    : type == GGML_TYPE_Q3_PLE_K160_UE4M4
                        ? ggml_rocmfp3_ple_dequantize_k160(wire.data() + row_index * 70, 70, reference.data() + row_index * width, width)
                        : ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data() + row_index * 70, 70, reference.data() + row_index * width, width);
                CHECK(dequant_status == GGML_ROCMFP3_PLE_OK);
            }
            const std::array<int32_t, selected_rows> pattern = { 0, 8, 8, 3, 1, 7, 2 };
            for (int64_t row = 0; row < selected_rows; ++row) {
                selected[(batch * heads + head) * selected_rows + row] = pattern[row];
            }
        }
    }

    CHECK(wire.size() == ggml_nbytes(weights));
    ggml_backend_tensor_set(weights, wire.data(), 0, wire.size());
    ggml_backend_tensor_set(rows, selected.data(), 0, selected.size() * sizeof(int32_t));
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(selected_row_count * width);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (int64_t batch = 0; batch < batches; ++batch) {
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t row = 0; row < selected_rows; ++row) {
                const size_t selected_index = (size_t) ((batch * heads + head) * selected_rows + row);
                const size_t source_index = (size_t) ((batch * heads + head) * source_rows + selected[selected_index]);
                for (int col = 0; col < width; ++col) {
                    CHECK(same_f32(actual[selected_index * width + col], reference[source_index * width + col]));
                }
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return 0;
}

static int test_cpu_get_rows_batched() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(backend != nullptr);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_UE4M4_G16, 16, 2) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_UE4M4, 16, 2) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_RZ_S3, 16, 2) == 0);
    ggml_backend_free(backend);
    return 0;
}

static int test_optional_gpu_get_rows() {
    if (std::getenv("GGML_PLE_REQUIRE_GPU") == nullptr) {
        return 0;
    }
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, "GGML_PLE_REQUIRE_GPU requires a HIP/ROCm test binary; refusing non-HIP GPU evidence\n");
    return 1;
#else
    ggml_backend_load_all();
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
        if (!is_rocm_gpu_device(candidate)) {
            continue;
        }
        if (device_supports_ple_get_rows(candidate, GGML_TYPE_Q3_PLE_UE4M4_G16, 32) &&
            device_supports_ple_get_rows(candidate, GGML_TYPE_Q3_PLE_UE4M4_G16, 160) &&
            device_supports_ple_get_rows(candidate, GGML_TYPE_Q3_PLE_K160_UE4M4, 160) &&
            device_supports_ple_get_rows(candidate, GGML_TYPE_Q3_PLE_K160_RZ_S3, 160)) {
            gpu = candidate;
            break;
        }
    }
    CHECK(gpu != nullptr);
    ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
    CHECK(backend != nullptr);
    std::printf("PLE GET_ROWS backend: %s (%s)\n", ggml_backend_dev_name(gpu), ggml_backend_dev_description(gpu));
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_UE4M4_G16, 1, 1) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_UE4M4, 1, 1) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_RZ_S3, 1, 1) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_UE4M4_G16, 16, 2) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_UE4M4, 16, 2) == 0);
    CHECK(run_get_rows_case(backend, GGML_TYPE_Q3_PLE_K160_RZ_S3, 16, 2) == 0);
    ggml_backend_free(backend);
    return 0;
#endif
}

static int test_qk32_golden_and_errors() {
    const auto input = fixture32();
    const auto golden = from_hex("bf5d44da7ebb88b4dd2e10695b5f");
    std::array<uint8_t, 14> wire{};
    std::array<uint8_t, 14> repeat{};
    std::array<float, 32> output{};
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), input.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(wire.begin(), wire.end(), golden.begin(), golden.end()));
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), input.size(), repeat.data(), repeat.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(wire == repeat);
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(wire.data(), wire.size(), output.data(), output.size()) == GGML_ROCMFP3_PLE_OK);
    for (float value : output) {
        CHECK(std::isfinite(value));
    }

    std::array<float, 32> zeros{};
    wire.fill(0xa5);
    CHECK(ggml_rocmfp3_ple_quantize_qk32(zeros.data(), zeros.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::all_of(wire.begin(), wire.end(), [](uint8_t value) { return value == 0; }));

    std::array<float, 32> invalid = input;
    invalid[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(ggml_rocmfp3_ple_quantize_qk32(invalid.data(), invalid.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_NONFINITE);
    invalid = input;
    invalid[3] = std::numeric_limits<float>::infinity();
    CHECK(ggml_rocmfp3_ple_quantize_qk32(invalid.data(), invalid.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_NONFINITE);
    CHECK(ggml_rocmfp3_ple_quantize_qk32(nullptr, 32, wire.data(), wire.size()) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), 31, wire.data(), wire.size()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), 32, wire.data(), 13) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(wire.data(), 13, output.data(), 32) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(wire.data(), 14, output.data(), 31) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    const size_t max_wire_size = std::numeric_limits<size_t>::max() - std::numeric_limits<size_t>::max() % 14;
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(wire.data(), max_wire_size, output.data(), 0) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    return 0;
}

static int test_every_code_dequantizes() {
    const int8_t codebook[8] = { 0, 1, 2, 4, 0, -1, -2, -4 };
    std::array<uint8_t, 32> codes{};
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = (uint8_t) (i % 8);
    }
    block_q3_ple_ue4m4_g16 block{};
    CHECK(ggml_rocmfp3_ple_pack_codes3(codes.data(), codes.size(), block.qs, sizeof(block.qs)) == GGML_ROCMFP3_PLE_OK);
    block.scales[0] = 0x60;
    block.scales[1] = 0x70;
    std::array<float, 32> output{};
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(&block, sizeof(block), output.data(), output.size()) == GGML_ROCMFP3_PLE_OK);
    for (int group = 0; group < 2; ++group) {
        const float scale = ggml_rocmfp3_ple_ue4m4_decode(block.scales[group]);
        for (int i = 0; i < 16; ++i) {
            const float expected = scale * codebook[codes[group * 16 + i]];
            CHECK(same_f32(output[group * 16 + i], expected));
        }
    }
    return 0;
}

static int test_k160_golden_and_fixed_decisions() {
    const auto input = fixture160();
    const auto golden = from_hex("bf5d44da7ebb88b4dd2e1069bb5d24da76bb88b4ed6e11699b5d20d236bb40a46d6e9148dbdc2291b6b940226d6b8148dad60291b4ad4522695b81445b5f5d5d616263646566");
    std::array<uint8_t, 70> direct{};
    std::array<uint8_t, 70> repeat{};
    CHECK(ggml_rocmfp3_ple_quantize_k160(input.data(), input.size(), direct.data(), direct.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(direct.begin(), direct.end(), golden.begin(), golden.end()));
    CHECK(ggml_rocmfp3_ple_quantize_k160(input.data(), input.size(), repeat.data(), repeat.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(direct == repeat);

    std::array<uint8_t, 70> blocks{};
    CHECK(ggml_rocmfp3_ple_quantize_qk32(input.data(), input.size(), blocks.data(), blocks.size()) == GGML_ROCMFP3_PLE_OK);
    std::array<uint8_t, 160> codes{};
    std::array<uint8_t, 10> metadata{};
    for (size_t block = 0; block < 5; ++block) {
        CHECK(ggml_rocmfp3_ple_unpack_codes3(blocks.data() + block * 14, 12, codes.data() + block * 32, 32) == GGML_ROCMFP3_PLE_OK);
        metadata[block * 2 + 0] = blocks[block * 14 + 12];
        metadata[block * 2 + 1] = blocks[block * 14 + 13];
    }
    std::array<uint8_t, 70> repacked{};
    CHECK(ggml_rocmfp3_ple_pack_codes3(codes.data(), codes.size(), repacked.data(), 60) == GGML_ROCMFP3_PLE_OK);
    std::copy(metadata.begin(), metadata.end(), repacked.begin() + 60);
    CHECK(repacked == direct);

    std::array<float, 160> direct_output{};
    std::array<float, 160> block_output{};
    CHECK(ggml_rocmfp3_ple_dequantize_k160(direct.data(), direct.size(), direct_output.data(), direct_output.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_dequantize_qk32(blocks.data(), blocks.size(), block_output.data(), block_output.size()) == GGML_ROCMFP3_PLE_OK);
    for (size_t i = 0; i < direct_output.size(); ++i) {
        CHECK(same_f32(direct_output[i], block_output[i]));
    }

    std::array<float, 160> invalid = input;
    invalid[159] = -std::numeric_limits<float>::infinity();
    CHECK(ggml_rocmfp3_ple_quantize_k160(invalid.data(), invalid.size(), direct.data(), direct.size()) == GGML_ROCMFP3_PLE_NONFINITE);
    CHECK(ggml_rocmfp3_ple_quantize_k160(input.data(), 320, direct.data(), direct.size()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_quantize_k160(input.data(), 160, direct.data(), 69) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_dequantize_k160(direct.data(), 69, direct_output.data(), 160) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    return 0;
}

static int test_type_traits_and_chunk_dispatch() {
    const auto input32 = fixture32();
    const auto input160 = fixture160();
    const auto golden32 = from_hex("bf5d44da7ebb88b4dd2e10695b5f");
    const auto golden160 = from_hex("bf5d44da7ebb88b4dd2e1069bb5d24da76bb88b4ed6e11699b5d20d236bb40a46d6e9148dbdc2291b6b940226d6b8148dad60291b4ad4522695b81445b5f5d5d616263646566");
    const ggml_type_traits * qk32 = ggml_get_type_traits(GGML_TYPE_Q3_PLE_UE4M4_G16);
    const ggml_type_traits * k160 = ggml_get_type_traits(GGML_TYPE_Q3_PLE_K160_UE4M4);
    CHECK(qk32->from_float_ref != nullptr && qk32->to_float != nullptr);
    CHECK(k160->from_float_ref != nullptr && k160->to_float != nullptr);

    std::array<uint8_t, 14> wire32{};
    std::array<uint8_t, 70> wire160{};
    qk32->from_float_ref(input32.data(), wire32.data(), 32);
    k160->from_float_ref(input160.data(), wire160.data(), 160);
    CHECK(std::equal(wire32.begin(), wire32.end(), golden32.begin(), golden32.end()));
    CHECK(std::equal(wire160.begin(), wire160.end(), golden160.begin(), golden160.end()));

    wire32.fill(0);
    wire160.fill(0);
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q3_PLE_UE4M4_G16, input32.data(), wire32.data(), 0, 1, 32, nullptr) == 14);
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q3_PLE_K160_UE4M4, input160.data(), wire160.data(), 0, 1, 160, nullptr) == 70);
    CHECK(std::equal(wire32.begin(), wire32.end(), golden32.begin(), golden32.end()));
    CHECK(std::equal(wire160.begin(), wire160.end(), golden160.begin(), golden160.end()));
    return 0;
}

static int refresh_descriptor(
        ggml_rocmfp3_ple_bundle_v1 & bundle,
        const uint64_t * offsets,
        const uint64_t * counts,
        size_t head_count) {
    return ggml_rocmfp3_ple_descriptor_sha256(&bundle, offsets, counts, head_count, bundle.descriptor_sha256);
}

static ggml_rocmfp3_ple_bundle_v1 make_bundle(
        uint64_t row_count,
        uint32_t head_count,
        const uint64_t * offsets,
        const uint64_t * counts) {
    ggml_rocmfp3_ple_bundle_v1 bundle{};
    bundle.version = GGML_ROCMFP3_PLE_BUNDLE_VERSION;
    bundle.wire_type = GGML_TYPE_Q3_PLE_K160_UE4M4;
    bundle.row_width = 160;
    bundle.row_bytes = 70;
    bundle.row_count = row_count;
    bundle.head_count = head_count;
    bundle.layout = GGML_ROCMFP3_PLE_LAYOUT_JOINED;
    bundle.page_bytes = GGML_ROCMFP3_PLE_PAGE_BYTES;
    bundle.page_trailer_bytes = GGML_ROCMFP3_PLE_PAGE_TRAILER_BYTES;
    bundle.rows_per_page = GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
    bundle.integrity_policy = GGML_ROCMFP3_PLE_INTEGRITY_SHA256_BUNDLE_V1;
    bundle.cache_policy = GGML_ROCMFP3_PLE_CACHE_EMPTY_FIRST_RR_FIXTURE_V1;
    bundle.has_mtp = 0;
    bundle.page_count = 1 + (row_count - 1) / GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
    bundle.cache_slot_count = 4;
    bundle.host_cache_bytes = bundle.cache_slot_count * GGML_ROCMFP3_PLE_PAGE_BYTES;
    bundle.device_cache_bytes = bundle.cache_slot_count * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES;
    bundle.available_ops = GGML_ROCMFP3_PLE_OP_SERIALIZE |
                           GGML_ROCMFP3_PLE_OP_CPU_GET_ROWS |
                           GGML_ROCMFP3_PLE_OP_HIP_GET_ROWS |
                           GGML_ROCMFP3_PLE_OP_PAGE_CODEC |
                           GGML_ROCMFP3_PLE_OP_ROW_PLAN |
                           GGML_ROCMFP3_PLE_OP_CACHE_PLAN |
                           GGML_ROCMFP3_PLE_OP_LAYOUT_COPY;
    bundle.qualified_ops = bundle.available_ops;
    for (size_t i = 0; i < GGML_ROCMFP3_PLE_SHA256_BYTES; ++i) {
        bundle.bundle_sha256[i] = (uint8_t) (0xa0 + i);
        bundle.target_sha256[i] = (uint8_t) (i + 1);
        bundle.runtime_sha256[i] = (uint8_t) (i + 33);
        bundle.payload_sha256[i] = (uint8_t) (i + 65);
        bundle.source_manifest_sha256[i] = (uint8_t) (i + 97);
        bundle.producer_sha256[i] = (uint8_t) (i + 129);
        bundle.logical_name_sha256[i] = (uint8_t) (i + 161);
    }
    if (refresh_descriptor(bundle, offsets, counts, head_count) != GGML_ROCMFP3_PLE_OK) {
        std::abort();
    }
    return bundle;
}

static int test_bundle_manifest_and_operations() {
    const std::array<uint64_t, 3> offsets = { 0, 4, 7 };
    const std::array<uint64_t, 3> counts = { 4, 3, 5 };
    ggml_rocmfp3_ple_bundle_v1 bundle = make_bundle(12, 3, offsets.data(), counts.data());

    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_SERIALIZE) == GGML_ROCMFP3_PLE_OPERATION_QUALIFIED);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_SERVING) == GGML_ROCMFP3_PLE_OPERATION_CLOSED);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_QUALITY) == GGML_ROCMFP3_PLE_OPERATION_CLOSED);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_PERFORMANCE) == GGML_ROCMFP3_PLE_OPERATION_CLOSED);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_SERIALIZE | GGML_ROCMFP3_PLE_OP_PAGE_CODEC) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    auto available_only = bundle;
    available_only.qualified_ops &= ~GGML_ROCMFP3_PLE_OP_PAGE_CODEC;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&available_only, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&available_only, GGML_ROCMFP3_PLE_OP_PAGE_CODEC) == GGML_ROCMFP3_PLE_OPERATION_AVAILABLE);
    CHECK(ggml_rocmfp3_ple_bundle_operation_state(&bundle, GGML_ROCMFP3_PLE_OP_PAGING_RUNTIME) == GGML_ROCMFP3_PLE_OPERATION_CLOSED);

    auto descriptor_bundle = bundle;
    const auto logical_name = from_hex("f29d29aa33b6094ede88020a9174f1fed34a173890508a46fe532971e10d5f41");
    const auto descriptor_payload = from_hex("60b1a9e9c7ec81599d5278e9fa925b2a81cf3a6fbd3941acc7edf3fa1ebcf474");
    const auto descriptor_golden = from_hex("bb9cca10c429d10f06509022ab39c7810e12a977610b5d1f296cc5ea6bac0d1e");
    std::copy(logical_name.begin(), logical_name.end(), descriptor_bundle.logical_name_sha256);
    std::copy(descriptor_payload.begin(), descriptor_payload.end(), descriptor_bundle.payload_sha256);
    CHECK(refresh_descriptor(descriptor_bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(descriptor_golden.begin(), descriptor_golden.end(), descriptor_bundle.descriptor_sha256));

    uint64_t page_count = 0;
    CHECK(ggml_rocmfp3_ple_page_count(320001536, &page_count) == GGML_ROCMFP3_PLE_OK);
    CHECK(page_count == 5614063);
    CHECK(ggml_rocmfp3_ple_page_count(0, &page_count) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_page_count(1, nullptr) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);

    auto invalid = bundle;
    invalid.version = 2;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.row_bytes = 69;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.qualified_ops |= GGML_ROCMFP3_PLE_OP_SERVING;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    std::memset(invalid.target_sha256, 0, sizeof(invalid.target_sha256));
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    std::memset(invalid.bundle_sha256, 0, sizeof(invalid.bundle_sha256));
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    std::memset(invalid.producer_sha256, 0, sizeof(invalid.producer_sha256));
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.rows_per_page = 56;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.integrity_policy = UINT32_MAX;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.cache_policy = UINT32_MAX;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.cache_slot_count = 0;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.device_cache_bytes -= 1;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.has_mtp = 1;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.mtp_sha256[0] = 1;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.has_mtp = 1;
    invalid.mtp_sha256[0] = 1;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    invalid = bundle;
    invalid.descriptor_sha256[0] ^= 1;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_BINDING_MISMATCH);

    auto bad_offsets = offsets;
    bad_offsets[1] = 5;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, bad_offsets.data(), counts.data(), bad_offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    auto bad_counts = counts;
    bad_counts[2] = 4;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, offsets.data(), bad_counts.data(), bad_counts.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, offsets.data(), counts.data(), 2) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);

    invalid = bundle;
    invalid.wire_type = GGML_TYPE_Q3_PLE_UE4M4_G16;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    invalid = bundle;
    invalid.wire_type = UINT32_MAX;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&invalid, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    return 0;
}

static int test_k160_page_codec() {
    const std::array<uint64_t, 3> offsets = { 0, 20, 40 };
    const std::array<uint64_t, 3> counts = { 20, 20, 20 };
    auto bundle = make_bundle(60, 3, offsets.data(), counts.data());

    std::array<uint8_t, 60 * 70> rows{};
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = (uint8_t) ((i * 37 + 11) & 255);
    }
    const auto payload_digest = from_hex("7564563a656555a657e5cb562b2d886a9ebb3cbb366e3b7961687eb71c5f7c3f");
    std::copy(payload_digest.begin(), payload_digest.end(), bundle.payload_sha256);
    CHECK(refresh_descriptor(bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_payload_validate(&bundle, rows.data(), rows.size()) == GGML_ROCMFP3_PLE_OK);
    auto corrupt_payload = rows;
    corrupt_payload[0] ^= 1;
    CHECK(ggml_rocmfp3_ple_payload_validate(&bundle, corrupt_payload.data(), corrupt_payload.size()) == GGML_ROCMFP3_PLE_HASH_MISMATCH);

    std::array<uint8_t, GGML_ROCMFP3_PLE_PAGE_BYTES> page{};
    std::array<uint8_t, GGML_ROCMFP3_PLE_PAGE_BYTES> repeat{};
    CHECK(ggml_rocmfp3_ple_encode_page(&bundle, 0, rows.data(), 57 * 70, page.data(), page.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_encode_page(&bundle, 0, rows.data(), 57 * 70, repeat.data(), repeat.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(page == repeat);
    CHECK(std::memcmp(page.data() + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES, "PLEK1601", 8) == 0);
    CHECK(std::all_of(page.begin() + 57 * 70, page.begin() + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES, [](uint8_t value) { return value == 0; }));
    const auto full_digest = from_hex("83ebbc3353c88423ff8b9349302a8c55ebb34bd5ea3430d3aacf846b74588bbe");
    CHECK(std::equal(full_digest.begin(), full_digest.end(), page.begin() + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES + 32));
    CHECK(std::equal(std::begin(bundle.bundle_sha256), std::end(bundle.bundle_sha256), page.begin() + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES + 64));

    std::array<uint8_t, 57 * 70> decoded{};
    ggml_rocmfp3_ple_page_info info{};
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 0, page.data(), page.size(), decoded.data(), decoded.size(), &info) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(decoded.begin(), decoded.end(), rows.begin()));
    CHECK(info.page_index == 0 && info.first_row == 0 && info.valid_rows == 57);
    CHECK(std::equal(full_digest.begin(), full_digest.end(), info.page_sha256));

    std::array<uint8_t, 3 * 70> tail{};
    CHECK(ggml_rocmfp3_ple_encode_page(&bundle, 1, rows.data() + 57 * 70, tail.size(), page.data(), page.size()) == GGML_ROCMFP3_PLE_OK);
    const auto tail_digest = from_hex("63248f04f5b375df6e5c8dc8831c764be7726ced67749862968be50740df2ca0");
    CHECK(std::equal(tail_digest.begin(), tail_digest.end(), page.begin() + GGML_ROCMFP3_PLE_PAGE_DATA_BYTES + 32));
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 1, page.data(), page.size(), tail.data(), tail.size(), &info) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(tail.begin(), tail.end(), rows.begin() + 57 * 70));
    CHECK(info.page_index == 1 && info.first_row == 57 && info.valid_rows == 3);

    auto corrupt = page;
    corrupt[4] ^= 1;
    tail.fill(0xa5);
    const auto untouched = tail;
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 1, corrupt.data(), corrupt.size(), tail.data(), tail.size(), &info) == GGML_ROCMFP3_PLE_HASH_MISMATCH);
    CHECK(tail == untouched);
    corrupt = page;
    corrupt[GGML_ROCMFP3_PLE_PAGE_DATA_BYTES] ^= 1;
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 1, corrupt.data(), corrupt.size(), tail.data(), tail.size(), &info) == GGML_ROCMFP3_PLE_INVALID_PAGE);
    auto wrong_bundle = bundle;
    wrong_bundle.bundle_sha256[0] ^= 1;
    CHECK(ggml_rocmfp3_ple_decode_page(&wrong_bundle, 1, page.data(), page.size(), tail.data(), tail.size(), &info) == GGML_ROCMFP3_PLE_BINDING_MISMATCH);
    CHECK(ggml_rocmfp3_ple_encode_page(&bundle, 2, rows.data(), 0, page.data(), page.size()) == GGML_ROCMFP3_PLE_INVALID_PAGE);
    CHECK(ggml_rocmfp3_ple_encode_page(&bundle, 1, rows.data(), 209, page.data(), page.size()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 1, page.data(), page.size() - 1, tail.data(), tail.size(), &info) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    CHECK(ggml_rocmfp3_ple_decode_page(&bundle, 1, page.data(), page.size(), tail.data(), tail.size() - 1, &info) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);
    return 0;
}

static int test_row_and_cache_plans() {
    const std::array<int64_t, 8> rows = { 114, 0, 114, 56, 57, 299, 58, 0 };
    std::array<uint64_t, rows.size()> scratch{};
    std::array<uint64_t, rows.size()> unique_pages{};
    std::array<uint32_t, rows.size()> request_page_indices{};
    std::array<uint16_t, rows.size()> request_row_offsets{};
    size_t unique_count = 99;
    CHECK(ggml_rocmfp3_ple_plan_rows(rows.data(), rows.size(), 300, scratch.data(), scratch.size(), unique_pages.data(), request_page_indices.data(), request_row_offsets.data(), rows.size(), &unique_count) == GGML_ROCMFP3_PLE_OK);
    CHECK(unique_count == 4);
    CHECK(std::equal(unique_pages.begin(), unique_pages.begin() + 4, std::array<uint64_t, 4>{ 0, 1, 2, 5 }.begin()));
    CHECK((request_page_indices == std::array<uint32_t, 8>{ 2, 0, 2, 0, 1, 3, 1, 0 }));
    CHECK((request_row_offsets == std::array<uint16_t, 8>{ 0, 0, 0, 56, 0, 14, 1, 0 }));

    auto bad_rows = rows;
    bad_rows[3] = -1;
    unique_pages.fill(UINT64_MAX);
    request_page_indices.fill(UINT32_MAX);
    request_row_offsets.fill(UINT16_MAX);
    unique_count = 99;
    const auto scratch_before = scratch;
    const auto pages_before = unique_pages;
    const auto indices_before = request_page_indices;
    const auto offsets_before = request_row_offsets;
    CHECK(ggml_rocmfp3_ple_plan_rows(bad_rows.data(), bad_rows.size(), 300, scratch.data(), scratch.size(), unique_pages.data(), request_page_indices.data(), request_row_offsets.data(), bad_rows.size(), &unique_count) == GGML_ROCMFP3_PLE_INVALID_ROW);
    CHECK(scratch == scratch_before && unique_pages == pages_before && request_page_indices == indices_before && request_row_offsets == offsets_before && unique_count == 99);
    bad_rows = rows;
    bad_rows[3] = 300;
    CHECK(ggml_rocmfp3_ple_plan_rows(bad_rows.data(), bad_rows.size(), 300, scratch.data(), scratch.size(), unique_pages.data(), request_page_indices.data(), request_row_offsets.data(), bad_rows.size(), &unique_count) == GGML_ROCMFP3_PLE_INVALID_ROW);
    CHECK(ggml_rocmfp3_ple_plan_rows(rows.data(), rows.size(), 300, scratch.data(), 3, unique_pages.data(), request_page_indices.data(), request_row_offsets.data(), rows.size(), &unique_count) == GGML_ROCMFP3_PLE_CAPACITY);
    CHECK(ggml_rocmfp3_ple_plan_rows(nullptr, 0, 300, nullptr, 0, nullptr, nullptr, nullptr, 0, &unique_count) == GGML_ROCMFP3_PLE_OK && unique_count == 0);
    auto alias_rows = rows;
    const auto alias_rows_before = alias_rows;
    unique_count = 99;
    CHECK(ggml_rocmfp3_ple_plan_rows(
            alias_rows.data(), alias_rows.size(), 300,
            reinterpret_cast<uint64_t *>(alias_rows.data()), alias_rows.size(),
            unique_pages.data(), request_page_indices.data(), request_row_offsets.data(),
            alias_rows.size(), &unique_count) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(alias_rows == alias_rows_before && unique_count == 99);

    const std::array<uint64_t, 4> pages = { 0, 1, 2, 5 };
    const std::array<uint64_t, 4> resident = { 2, GGML_ROCMFP3_PLE_EMPTY_PAGE, 4, 0 };
    std::array<uint64_t, 4> planned{};
    std::array<uint32_t, 4> page_slots{};
    std::array<uint64_t, 4> miss_pages{};
    std::array<uint32_t, 4> miss_slots{};
    size_t miss_count = 99;
    uint32_t new_cursor = UINT32_MAX;
    CHECK(ggml_rocmfp3_ple_plan_cache(
            pages.data(), pages.size(), 6,
            resident.data(), resident.size(), 2,
            planned.data(), planned.size(),
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            miss_slots.data(), miss_slots.size(),
            &miss_count, &new_cursor) == GGML_ROCMFP3_PLE_OK);
    CHECK((planned == std::array<uint64_t, 4>{ 2, 1, 5, 0 }));
    CHECK((page_slots == std::array<uint32_t, 4>{ 3, 1, 0, 2 }));
    CHECK(miss_count == 2);
    CHECK(std::equal(miss_pages.begin(), miss_pages.begin() + 2, std::array<uint64_t, 2>{ 1, 5 }.begin()));
    CHECK(std::equal(miss_slots.begin(), miss_slots.begin() + 2, std::array<uint32_t, 2>{ 1, 2 }.begin()));
    CHECK(new_cursor == 3);

    auto duplicate_resident = resident;
    duplicate_resident[1] = 2;
    planned.fill(77);
    page_slots.fill(77);
    miss_pages.fill(77);
    miss_slots.fill(77);
    miss_count = 99;
    new_cursor = 99;
    const auto planned_before = planned;
    CHECK(ggml_rocmfp3_ple_plan_cache(
            pages.data(), pages.size(), 6,
            duplicate_resident.data(), duplicate_resident.size(), 2,
            planned.data(), planned.size(),
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            miss_slots.data(), miss_slots.size(),
            &miss_count, &new_cursor) == GGML_ROCMFP3_PLE_INVALID_PLAN);
    CHECK(planned == planned_before && miss_count == 99 && new_cursor == 99);
    const std::array<uint64_t, 4> unsorted = { 0, 2, 1, 5 };
    CHECK(ggml_rocmfp3_ple_plan_cache(
            unsorted.data(), unsorted.size(), 6,
            resident.data(), resident.size(), 2,
            planned.data(), planned.size(),
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            miss_slots.data(), miss_slots.size(),
            &miss_count, &new_cursor) == GGML_ROCMFP3_PLE_INVALID_PLAN);
    CHECK(ggml_rocmfp3_ple_plan_cache(
            pages.data(), pages.size(), 6,
            resident.data(), resident.size(), 2,
            planned.data(), planned.size() - 1,
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            miss_slots.data(), miss_slots.size(),
            &miss_count, &new_cursor) == GGML_ROCMFP3_PLE_CAPACITY);
    auto alias_resident = resident;
    const auto alias_before = alias_resident;
    CHECK(ggml_rocmfp3_ple_plan_cache(
            pages.data(), pages.size(), 6,
            alias_resident.data(), alias_resident.size(), 2,
            alias_resident.data(), alias_resident.size(),
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            miss_slots.data(), miss_slots.size(),
            &miss_count, &new_cursor) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(alias_resident == alias_before);
    std::array<uint32_t, 4> cursor_alias_slots{};
    const auto cursor_alias_before = cursor_alias_slots;
    CHECK(ggml_rocmfp3_ple_plan_cache(
            pages.data(), pages.size(), 6,
            resident.data(), resident.size(), 2,
            planned.data(), planned.size(),
            page_slots.data(), page_slots.size(),
            miss_pages.data(), miss_pages.size(),
            cursor_alias_slots.data(), cursor_alias_slots.size(),
            &miss_count, cursor_alias_slots.data()) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(cursor_alias_slots == cursor_alias_before);
    return 0;
}

static int test_joined_per_head_round_trip() {
    const std::array<uint64_t, 3> offsets = { 0, 4, 7 };
    const std::array<uint64_t, 3> counts = { 4, 3, 5 };
    auto bundle = make_bundle(12, 3, offsets.data(), counts.data());
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    auto per_head_bundle = bundle;
    per_head_bundle.layout = GGML_ROCMFP3_PLE_LAYOUT_PER_HEAD;
    CHECK(ggml_rocmfp3_ple_bundle_validate(&per_head_bundle, offsets.data(), counts.data(), offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(
            std::begin(bundle.descriptor_sha256), std::end(bundle.descriptor_sha256),
            std::begin(per_head_bundle.descriptor_sha256)));

    std::array<uint8_t, 12 * 70> joined{};
    for (size_t i = 0; i < joined.size(); ++i) {
        joined[i] = (uint8_t) ((i * 13 + 7) & 255);
    }
    std::array<uint8_t, 4 * 70> head0{};
    std::array<uint8_t, 3 * 70> head1{};
    std::array<uint8_t, 5 * 70> head2{};
    std::array<uint8_t *, 3> head_outputs = { head0.data(), head1.data(), head2.data() };
    const std::array<size_t, 3> head_sizes = { head0.size(), head1.size(), head2.size() };
    CHECK(ggml_rocmfp3_ple_split_heads(&bundle, offsets.data(), counts.data(), offsets.size(), joined.data(), joined.size(), head_outputs.data(), head_sizes.data()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(head0.begin(), head0.end(), joined.begin()));
    CHECK(std::equal(head1.begin(), head1.end(), joined.begin() + 4 * 70));
    CHECK(std::equal(head2.begin(), head2.end(), joined.begin() + 7 * 70));

    std::array<uint8_t, 12 * 70> rejoined{};
    const std::array<const uint8_t *, 3> head_inputs = { head0.data(), head1.data(), head2.data() };
    CHECK(ggml_rocmfp3_ple_join_heads(&bundle, offsets.data(), counts.data(), offsets.size(), head_inputs.data(), head_sizes.data(), rejoined.data(), rejoined.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(rejoined == joined);

    auto bad_offsets = offsets;
    bad_offsets[1] = 5;
    head0.fill(0xa5);
    const auto head0_before = head0;
    CHECK(ggml_rocmfp3_ple_split_heads(&bundle, bad_offsets.data(), counts.data(), bad_offsets.size(), joined.data(), joined.size(), head_outputs.data(), head_sizes.data()) == GGML_ROCMFP3_PLE_INVALID_MANIFEST);
    CHECK(head0 == head0_before);
    auto bad_sizes = head_sizes;
    bad_sizes[1] -= 1;
    CHECK(ggml_rocmfp3_ple_split_heads(&bundle, offsets.data(), counts.data(), offsets.size(), joined.data(), joined.size(), head_outputs.data(), bad_sizes.data()) == GGML_ROCMFP3_PLE_SIZE_MISMATCH);

    std::array<uint8_t, 12 * 70> overlap{};
    std::copy(joined.begin(), joined.end(), overlap.begin());
    std::array<uint8_t *, 3> overlap_outputs = {
        overlap.data(),
        overlap.data() + 4 * 70,
        overlap.data() + 7 * 70,
    };
    const auto overlap_before = overlap;
    CHECK(ggml_rocmfp3_ple_split_heads(&bundle, offsets.data(), counts.data(), offsets.size(), overlap.data(), overlap.size(), overlap_outputs.data(), head_sizes.data()) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(overlap == overlap_before);
    const std::array<const uint8_t *, 3> overlap_inputs = {
        overlap.data(),
        overlap.data() + 4 * 70,
        overlap.data() + 7 * 70,
    };
    CHECK(ggml_rocmfp3_ple_join_heads(&per_head_bundle, offsets.data(), counts.data(), offsets.size(), overlap_inputs.data(), head_sizes.data(), overlap.data(), overlap.size()) == GGML_ROCMFP3_PLE_INVALID_ARGUMENT);
    CHECK(overlap == overlap_before);
    return 0;
}

static int test_optional_gpu_paged_cache() {
    if (std::getenv("GGML_PLE_REQUIRE_GPU") == nullptr) {
        return 0;
    }
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, "GGML_PLE_REQUIRE_GPU requires a HIP/ROCm test binary; refusing non-HIP GPU evidence\n");
    return 1;
#else
    constexpr uint64_t logical_rows = 300;
    constexpr uint32_t head_count = 16;
    constexpr uint32_t batch_count = 2;
    constexpr uint32_t plane_count = head_count * batch_count;
    constexpr uint32_t slot_count = 4;
    constexpr uint32_t rows_per_page = GGML_ROCMFP3_PLE_K160_ROWS_PER_PAGE;
    constexpr uint32_t physical_rows = slot_count * rows_per_page;
    constexpr size_t row_bytes = 70;
    constexpr size_t page_count = 6;
    constexpr size_t request_count = 8;

    const std::array<uint64_t, 1> head_offsets = { 0 };
    const std::array<uint64_t, 1> head_rows = { logical_rows };
    auto bundle = make_bundle(logical_rows, 1, head_offsets.data(), head_rows.data());

    std::array<uint8_t, logical_rows * row_bytes> logical{};
    for (uint64_t row = 0; row < logical_rows; ++row) {
        std::array<float, 160> values{};
        for (size_t col = 0; col < values.size(); ++col) {
            values[col] = (float) (((int) ((row * 17 + col * 3) % 23) - 11) * 0.0625);
        }
        CHECK(ggml_rocmfp3_ple_quantize_k160(values.data(), values.size(), logical.data() + row * row_bytes, row_bytes) == GGML_ROCMFP3_PLE_OK);
    }
    const auto payload_digest = from_hex("9cbae11e9fdcf2ff8f0d1bd317c009d6669ca40050b02cea6ae4c717ea94be38");
    std::copy(payload_digest.begin(), payload_digest.end(), bundle.payload_sha256);
    CHECK(refresh_descriptor(bundle, head_offsets.data(), head_rows.data(), head_offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_bundle_validate(&bundle, head_offsets.data(), head_rows.data(), head_offsets.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(ggml_rocmfp3_ple_payload_validate(&bundle, logical.data(), logical.size()) == GGML_ROCMFP3_PLE_OK);

    using page_bytes_t = std::array<uint8_t, GGML_ROCMFP3_PLE_PAGE_BYTES>;
    using page_set_t = std::array<page_bytes_t, page_count>;
    page_set_t pages{};
    for (size_t page = 0; page < page_count; ++page) {
        const size_t first_row = page * rows_per_page;
        const size_t valid_rows = std::min<size_t>(rows_per_page, logical_rows - first_row);
        CHECK(ggml_rocmfp3_ple_encode_page(
                &bundle, page, logical.data() + first_row * row_bytes, valid_rows * row_bytes,
                pages[page].data(), pages[page].size()) == GGML_ROCMFP3_PLE_OK);
    }

    struct cache_state {
        std::array<uint64_t, slot_count> resident_pages;
        std::array<uint64_t, slot_count> generations;
        std::array<uint8_t, slot_count * GGML_ROCMFP3_PLE_PAGE_BYTES> host_pages;
        std::array<uint8_t, slot_count * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES> device_rows;
        uint32_t replacement_cursor;
        uint64_t route_count;
    };

    auto state_equal = [](const cache_state & a, const cache_state & b) {
        return a.resident_pages == b.resident_pages &&
               a.generations == b.generations &&
               a.host_pages == b.host_pages &&
               a.device_rows == b.device_rows &&
               a.replacement_cursor == b.replacement_cursor &&
               a.route_count == b.route_count;
    };

    cache_state state{};
    state.resident_pages = { 2, GGML_ROCMFP3_PLE_EMPTY_PAGE, 4, 0 };
    state.generations = { 1, 0, 1, 1 };
    state.replacement_cursor = 2;
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
        const uint64_t page = state.resident_pages[slot];
        if (page == GGML_ROCMFP3_PLE_EMPTY_PAGE) {
            continue;
        }
        const size_t valid_rows = std::min<size_t>(rows_per_page, logical_rows - page * rows_per_page);
        std::array<uint8_t, GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES> decoded{};
        ggml_rocmfp3_ple_page_info info{};
        CHECK(ggml_rocmfp3_ple_decode_page(
                &bundle, page, pages[page].data(), pages[page].size(), decoded.data(), valid_rows * row_bytes,
                &info) == GGML_ROCMFP3_PLE_OK);
        std::copy(pages[page].begin(), pages[page].end(), state.host_pages.begin() + slot * GGML_ROCMFP3_PLE_PAGE_BYTES);
        std::copy_n(pages[page].begin(), GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES,
                    state.device_rows.begin() + slot * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES);
    }

    using request_t = std::array<int64_t, request_count>;
    using remapped_t = std::array<int32_t, request_count>;
    using miss_slots_t = std::array<uint32_t, slot_count>;

    auto prepare_transaction = [&](
            const request_t & request,
            const page_set_t & page_set,
            const ggml_rocmfp3_ple_bundle_v1 & transaction_bundle,
            const std::array<uint64_t, slot_count> & expected_generations,
            size_t planner_capacity,
            cache_state & candidate,
            remapped_t & remapped,
            miss_slots_t & copied_slots,
            size_t & copied_count) -> int {
        if (expected_generations != state.generations) {
            return GGML_ROCMFP3_PLE_INVALID_PLAN;
        }

        std::array<uint64_t, request_count> scratch_pages{};
        std::array<uint64_t, request_count> unique_pages{};
        std::array<uint32_t, request_count> request_page_indices{};
        std::array<uint16_t, request_count> request_row_offsets{};
        size_t unique_count = 0;
        int status = ggml_rocmfp3_ple_plan_rows(
                request.data(), request.size(), logical_rows,
                scratch_pages.data(), planner_capacity,
                unique_pages.data(), request_page_indices.data(), request_row_offsets.data(),
                planner_capacity, &unique_count);
        if (status != GGML_ROCMFP3_PLE_OK) {
            return status;
        }
        if (unique_count > slot_count) {
            return GGML_ROCMFP3_PLE_CAPACITY;
        }

        std::array<uint64_t, slot_count> planned_pages{};
        std::array<uint32_t, slot_count> unique_slots{};
        std::array<uint64_t, slot_count> miss_pages{};
        std::array<uint32_t, slot_count> miss_slots{};
        size_t miss_count = 0;
        uint32_t new_cursor = 0;
        status = ggml_rocmfp3_ple_plan_cache(
                unique_pages.data(), unique_count, page_count,
                state.resident_pages.data(), slot_count, state.replacement_cursor,
                planned_pages.data(), planned_pages.size(),
                unique_slots.data(), unique_slots.size(),
                miss_pages.data(), miss_pages.size(),
                miss_slots.data(), miss_slots.size(),
                &miss_count, &new_cursor);
        if (status != GGML_ROCMFP3_PLE_OK) {
            return status;
        }

        for (size_t i = 0; i < miss_count; ++i) {
            const uint64_t page = miss_pages[i];
            const size_t valid_rows = std::min<size_t>(rows_per_page, logical_rows - page * rows_per_page);
            std::array<uint8_t, GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES> decoded{};
            ggml_rocmfp3_ple_page_info info{};
            status = ggml_rocmfp3_ple_decode_page(
                    &transaction_bundle, page, page_set[page].data(), page_set[page].size(),
                    decoded.data(), valid_rows * row_bytes, &info);
            if (status != GGML_ROCMFP3_PLE_OK) {
                return status;
            }
        }

        cache_state next = state;
        for (size_t i = 0; i < miss_count; ++i) {
            const uint64_t page = miss_pages[i];
            const uint32_t slot = miss_slots[i];
            std::copy(page_set[page].begin(), page_set[page].end(),
                      next.host_pages.begin() + slot * GGML_ROCMFP3_PLE_PAGE_BYTES);
            std::copy_n(page_set[page].begin(), GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES,
                        next.device_rows.begin() + slot * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES);
            next.generations[slot] += 1;
        }
        next.resident_pages = planned_pages;
        next.replacement_cursor = new_cursor;

        remapped_t next_remapped{};
        for (size_t i = 0; i < request.size(); ++i) {
            const uint32_t slot = unique_slots[request_page_indices[i]];
            const uint32_t physical_row = slot * rows_per_page + request_row_offsets[i];
            if (physical_row >= physical_rows) {
                return GGML_ROCMFP3_PLE_INVALID_PLAN;
            }
            next_remapped[i] = (int32_t) physical_row;
            if (std::memcmp(
                    next.device_rows.data() + physical_row * row_bytes,
                    logical.data() + request[i] * row_bytes,
                    row_bytes) != 0) {
                return GGML_ROCMFP3_PLE_BINDING_MISMATCH;
            }
        }

        candidate = next;
        remapped = next_remapped;
        copied_slots = miss_slots;
        copied_count = miss_count;
        return GGML_ROCMFP3_PLE_OK;
    };

    const request_t request1 = { 114, 0, 114, 56, 57, 299, 58, 0 };
    auto expect_rejected_without_write = [&](
            const page_set_t & page_set,
            const ggml_rocmfp3_ple_bundle_v1 & transaction_bundle,
            const std::array<uint64_t, slot_count> & expected_generations,
            size_t planner_capacity) {
        const cache_state before = state;
        cache_state candidate = state;
        remapped_t remapped{};
        remapped.fill(-1);
        const remapped_t remapped_before = remapped;
        miss_slots_t copied_slots{};
        copied_slots.fill(UINT32_MAX);
        const miss_slots_t copied_before = copied_slots;
        size_t copied_count = SIZE_MAX;
        const int status = prepare_transaction(
                request1, page_set, transaction_bundle, expected_generations, planner_capacity,
                candidate, remapped, copied_slots, copied_count);
        CHECK(status != GGML_ROCMFP3_PLE_OK);
        CHECK(state_equal(state, before) && state_equal(candidate, before));
        CHECK(remapped == remapped_before && copied_slots == copied_before && copied_count == SIZE_MAX);
        CHECK(state.route_count == 0);
        return 0;
    };

    auto corrupt = pages;
    corrupt[1][0] ^= 1;
    CHECK(expect_rejected_without_write(corrupt, bundle, state.generations, request_count) == 0);
    corrupt = pages;
    corrupt[5][15 * row_bytes] ^= 1;
    CHECK(expect_rejected_without_write(corrupt, bundle, state.generations, request_count) == 0);
    auto wrong_bundle = bundle;
    wrong_bundle.bundle_sha256[0] ^= 1;
    CHECK(expect_rejected_without_write(pages, wrong_bundle, state.generations, request_count) == 0);
    corrupt = pages;
    std::swap(corrupt[1], corrupt[5]);
    CHECK(expect_rejected_without_write(corrupt, bundle, state.generations, request_count) == 0);
    auto stale_generations = state.generations;
    stale_generations[0] += 1;
    CHECK(expect_rejected_without_write(pages, bundle, stale_generations, request_count) == 0);
    CHECK(expect_rejected_without_write(pages, bundle, state.generations, 3) == 0);

    ggml_backend_load_all();
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
        if (is_rocm_gpu_device(candidate) &&
            device_supports_ple_get_rows(candidate, GGML_TYPE_Q3_PLE_K160_UE4M4, 160)) {
            gpu = candidate;
            break;
        }
    }
    CHECK(gpu != nullptr);
    ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
    CHECK(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    ggml_tensor * direct_weights = ggml_new_tensor_4d(
            ctx, GGML_TYPE_Q3_PLE_K160_UE4M4, 160, logical_rows, head_count, batch_count);
    ggml_tensor * cache_weights = ggml_new_tensor_4d(
            ctx, GGML_TYPE_Q3_PLE_K160_UE4M4, 160, physical_rows, head_count, batch_count);
    ggml_tensor * direct_rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, request_count, head_count, batch_count);
    ggml_tensor * cache_rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, request_count, head_count, batch_count);
    ggml_tensor * direct_output = ggml_get_rows(ctx, direct_weights, direct_rows);
    ggml_tensor * cache_output = ggml_get_rows(ctx, cache_weights, cache_rows);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, direct_output);
    ggml_build_forward_expand(graph, cache_output);
    CHECK(ggml_backend_supports_op(backend, direct_output));
    CHECK(ggml_backend_supports_op(backend, cache_output));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buffer != nullptr);

    const size_t logical_plane_bytes = logical_rows * row_bytes;
    const size_t cache_plane_bytes = physical_rows * row_bytes;
    std::vector<uint8_t> all_logical(plane_count * logical_plane_bytes);
    for (uint32_t plane = 0; plane < plane_count; ++plane) {
        std::copy(logical.begin(), logical.end(), all_logical.begin() + plane * logical_plane_bytes);
    }
    ggml_backend_tensor_set(direct_weights, all_logical.data(), 0, all_logical.size());
    for (uint32_t plane = 0; plane < plane_count; ++plane) {
        ggml_backend_tensor_set(cache_weights, state.device_rows.data(), plane * cache_plane_bytes, state.device_rows.size());
    }
    ggml_backend_synchronize(backend);

    auto apply_and_compare = [&](
            const request_t & request,
            const cache_state & prepared,
            const remapped_t & remapped,
            const miss_slots_t & copied_slots,
            size_t copied_count) {
        for (uint32_t plane = 0; plane < plane_count; ++plane) {
            for (size_t i = 0; i < copied_count; ++i) {
                const uint32_t slot = copied_slots[i];
                ggml_backend_tensor_set(
                        cache_weights,
                        prepared.device_rows.data() + slot * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES,
                        plane * cache_plane_bytes + slot * GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES,
                        GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES);
            }
        }
        ggml_backend_synchronize(backend);
        state = prepared;

        std::vector<int32_t> direct_indices(plane_count * request_count);
        std::vector<int32_t> cache_indices(plane_count * request_count);
        for (uint32_t plane = 0; plane < plane_count; ++plane) {
            for (size_t i = 0; i < request_count; ++i) {
                direct_indices[plane * request_count + i] = (int32_t) request[i];
                cache_indices[plane * request_count + i] = remapped[i];
            }
        }
        ggml_backend_tensor_set(direct_rows, direct_indices.data(), 0, direct_indices.size() * sizeof(int32_t));
        ggml_backend_tensor_set(cache_rows, cache_indices.data(), 0, cache_indices.size() * sizeof(int32_t));
        CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);

        std::vector<float> direct_values(plane_count * request_count * 160);
        std::vector<float> cache_values(direct_values.size());
        ggml_backend_tensor_get(direct_output, direct_values.data(), 0, direct_values.size() * sizeof(float));
        ggml_backend_tensor_get(cache_output, cache_values.data(), 0, cache_values.size() * sizeof(float));
        CHECK(std::memcmp(direct_values.data(), cache_values.data(), direct_values.size() * sizeof(float)) == 0);
        state.route_count += plane_count;
        return 0;
    };

    cache_state prepared1 = state;
    remapped_t remapped1{};
    miss_slots_t copied_slots1{};
    size_t copied_count1 = 0;
    CHECK(prepare_transaction(
            request1, pages, bundle, state.generations, request_count,
            prepared1, remapped1, copied_slots1, copied_count1) == GGML_ROCMFP3_PLE_OK);
    CHECK((prepared1.resident_pages == std::array<uint64_t, slot_count>{ 2, 1, 5, 0 }));
    CHECK(prepared1.replacement_cursor == 3 && copied_count1 == 2);
    CHECK(apply_and_compare(request1, prepared1, remapped1, copied_slots1, copied_count1) == 0);

    const request_t request2 = { 171, 57, 284, 114, 227, 228, 57, 170 };
    cache_state prepared2 = state;
    remapped_t remapped2{};
    miss_slots_t copied_slots2{};
    size_t copied_count2 = 0;
    CHECK(prepare_transaction(
            request2, pages, bundle, state.generations, request_count,
            prepared2, remapped2, copied_slots2, copied_count2) == GGML_ROCMFP3_PLE_OK);
    CHECK(copied_count2 == 2);
    CHECK(apply_and_compare(request2, prepared2, remapped2, copied_slots2, copied_count2) == 0);
    CHECK(state.route_count == 64);

    std::printf(
            "PLE paged HIP fixture: rows=%llu pages=%zu slots=%u heads=%u batches=%u transactions=2 routes=%llu copy_bytes=%zu\n",
            (unsigned long long) logical_rows, page_count, slot_count, head_count, batch_count,
            (unsigned long long) state.route_count,
            2 * 2 * plane_count * (size_t) GGML_ROCMFP3_PLE_K160_PAGE_ROW_BYTES);

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return 0;
#endif
}

static int test_rzs3_direct_k160_abi() {
    CHECK(GGML_TYPE_Q3_PLE_K160_RZ_S3 == 111);
    CHECK(GGML_TYPE_COUNT == 112);
    CHECK(sizeof(block_q3_ple_k160_rz_s3) == 70);
    CHECK(std::strcmp(ggml_type_name(GGML_TYPE_Q3_PLE_K160_RZ_S3), "q3_ple_k160_rz_s3") == 0);
    CHECK(ggml_blck_size(GGML_TYPE_Q3_PLE_K160_RZ_S3) == 160);
    CHECK(ggml_type_size(GGML_TYPE_Q3_PLE_K160_RZ_S3) == 70);
    CHECK(ggml_is_quantized(GGML_TYPE_Q3_PLE_K160_RZ_S3));
    CHECK(ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_RZ_S3, 160));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_RZ_S3, 32));
    CHECK(!ggml_rocmfp3_ple_validate_row_width(GGML_TYPE_Q3_PLE_K160_RZ_S3, 320));

    float scale = -1.0f;
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x00, &scale) == GGML_ROCMFP3_PLE_OK && same_f32(scale, 0.0f));
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x01, &scale) == GGML_ROCMFP3_PLE_OK && same_f32(scale, std::ldexp(1.0f, -10)));
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x07, &scale) == GGML_ROCMFP3_PLE_OK && same_f32(scale, std::ldexp(7.0f, -10)));
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x08, &scale) == GGML_ROCMFP3_PLE_OK && same_f32(scale, std::ldexp(8.0f, -10)));
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x7e, &scale) == GGML_ROCMFP3_PLE_OK && same_f32(scale, 224.0f));
    scale = 123.0f;
    CHECK(ggml_rocmfp3_ple_ue4m3_decode(0x7f, &scale) == GGML_ROCMFP3_PLE_INVALID_CODE);
    CHECK(same_f32(scale, 123.0f));
    for (int raw = 0; raw < 127; ++raw) {
        float cpu = 0.0f;
        CHECK(ggml_rocmfp3_ple_ue4m3_decode((uint8_t) raw, &cpu) == GGML_ROCMFP3_PLE_OK);
        CHECK(same_f32(cpu, ggml_cuda_q3_ple_ue4m3_decode((uint8_t) raw)));
    }
    CHECK(same_f32(ggml_cuda_q3_ple_ue4m3_decode(0x7f), 0.0f));

    const std::array<int, 8> mode0 = { 0, 1, 2, 4, 3, -1, -2, -4 };
    const std::array<int, 8> mode1 = { 0, 1, 2, 4, -3, -1, -2, -4 };
    for (int code = 0; code < 8; ++code) {
        CHECK(ggml_cuda_q3_ple_rz_s3_code_value(0, (uint8_t) code) == mode0[code]);
        CHECK(ggml_cuda_q3_ple_rz_s3_code_value(1, (uint8_t) code) == mode1[code]);
    }

    const auto input = fixture160();
    const auto golden = from_hex("a75d44da4eb788b8dd2e1071a35d24d246bb4844ce6e11899c5d201139b740246e6e9188dcdc2211b9b94022916b8144e4d60291c8ad4522915b8144af2fb031323132343333");
    std::array<uint8_t, 70> wire{};
    std::array<uint8_t, 70> repeat{};
    std::array<float, 160> output{};
    CHECK(ggml_rocmfp3_ple_quantize_k160_rz_s3(input.data(), input.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(wire.begin(), wire.end(), golden.begin(), golden.end()));
    CHECK(ggml_rocmfp3_ple_quantize_k160_rz_s3(input.data(), input.size(), repeat.data(), repeat.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(wire == repeat);
    repeat.fill(0xa5);
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q3_PLE_K160_RZ_S3, input.data(), repeat.data(), 0, 1, 160, nullptr) == 70);
    CHECK(repeat == wire);
    CHECK(ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data(), wire.size(), output.data(), output.size()) == GGML_ROCMFP3_PLE_OK);
    for (int i = 0; i < 160; ++i) {
        CHECK(same_f32(output[i], ggml_cuda_q3_ple_k160_rz_s3_value(wire.data(), i)));
    }

    const std::array<float, 10> mode_pattern = { -3.0f, -3.0f, -3.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f };
    std::array<float, 160> mode_input{};
    for (int i = 0; i < 160; ++i) {
        mode_input[i] = mode_pattern[i % mode_pattern.size()];
    }
    const auto mode_golden = from_hex("24e9221a49ba8846922ea291a48b6824e9221a49ba8846922ea291a48b6824e9221a49ba8846922ea291a48b6824e9221a49ba8846922ea291a48b68c0c0c0c0c0c0c0c0c0c0");
    CHECK(ggml_rocmfp3_ple_quantize_k160_rz_s3(mode_input.data(), mode_input.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::equal(wire.begin(), wire.end(), mode_golden.begin(), mode_golden.end()));
    CHECK(std::all_of(wire.begin() + 60, wire.end(), [](uint8_t metadata) { return metadata == 0xc0; }));
    CHECK(ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data(), wire.size(), output.data(), output.size()) == GGML_ROCMFP3_PLE_OK);
    for (int i = 0; i < 160; ++i) {
        CHECK(same_f32(output[i], mode_input[i]));
    }

    std::array<float, 160> zeros{};
    wire.fill(0xa5);
    CHECK(ggml_rocmfp3_ple_quantize_k160_rz_s3(zeros.data(), zeros.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_OK);
    CHECK(std::all_of(wire.begin(), wire.end(), [](uint8_t value) { return value == 0; }));

    std::array<float, 160> invalid = input;
    invalid[7] = std::numeric_limits<float>::quiet_NaN();
    wire.fill(0xa5);
    CHECK(ggml_rocmfp3_ple_quantize_k160_rz_s3(invalid.data(), invalid.size(), wire.data(), wire.size()) == GGML_ROCMFP3_PLE_NONFINITE);
    CHECK(std::all_of(wire.begin(), wire.end(), [](uint8_t value) { return value == 0xa5; }));
    wire.fill(0);
    wire[60 + 4] = 0x7f;
    output.fill(123.0f);
    CHECK(ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data(), wire.size(), output.data(), output.size()) == GGML_ROCMFP3_PLE_INVALID_CODE);
    CHECK(std::all_of(output.begin(), output.end(), [](float value) { return same_f32(value, 123.0f); }));
    wire[60 + 4] = 0xff;
    CHECK(ggml_rocmfp3_ple_dequantize_k160_rz_s3(wire.data(), wire.size(), output.data(), output.size()) == GGML_ROCMFP3_PLE_INVALID_CODE);

    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_K160_RZ_S3, 160) == GGML_CUDA_Q3_PLE_GET_ROWS_K160_RZ_S3);
    CHECK(ggml_cuda_q3_ple_get_rows_route(GGML_TYPE_Q3_PLE_K160_RZ_S3, 320) == GGML_CUDA_Q3_PLE_GET_ROWS_NONE);
    return 0;
}

int main() {
    CHECK(test_rzs3_direct_k160_abi() == 0);
    CHECK(test_registry_and_geometry() == 0);
    CHECK(test_ue4m4_grid_and_code_packing() == 0);
    CHECK(test_device_decode_contract() == 0);
    CHECK(test_qk32_golden_and_errors() == 0);
    CHECK(test_every_code_dequantizes() == 0);
    CHECK(test_k160_golden_and_fixed_decisions() == 0);
    CHECK(test_type_traits_and_chunk_dispatch() == 0);
    CHECK(test_release_fail_closed_dispatch() == 0);
    CHECK(test_cpu_rejects_general_matrix_use() == 0);
    CHECK(test_cpu_get_rows() == 0);
    CHECK(test_cpu_get_rows_batched() == 0);
    CHECK(test_optional_gpu_get_rows() == 0);
    CHECK(test_optional_gpu_paged_cache() == 0);
    CHECK(test_bundle_manifest_and_operations() == 0);
    CHECK(test_k160_page_codec() == 0);
    CHECK(test_row_and_cache_plans() == 0);
    CHECK(test_joined_per_head_round_trip() == 0);
    std::puts("PASS test-rocmfp3-ple-wire");
    return 0;
}
