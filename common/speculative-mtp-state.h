#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace common_speculative_mtp_state {

static constexpr uint32_t MAGIC = 0x4850544d;
static constexpr uint32_t VERSION = 1;
static constexpr size_t HEADER_SIZE = 3 * sizeof(uint32_t);

inline void write_u32(std::vector<uint8_t> & data, size_t offset, uint32_t value) {
    data[offset + 0] = (uint8_t) (value >> 0);
    data[offset + 1] = (uint8_t) (value >> 8);
    data[offset + 2] = (uint8_t) (value >> 16);
    data[offset + 3] = (uint8_t) (value >> 24);
}

inline uint32_t read_u32(const std::vector<uint8_t> & data, size_t offset) {
    return
        ((uint32_t) data[offset + 0] << 0) |
        ((uint32_t) data[offset + 1] << 8) |
        ((uint32_t) data[offset + 2] << 16) |
        ((uint32_t) data[offset + 3] << 24);
}

inline bool encode(const std::vector<float> & pending_h, std::vector<uint8_t> & data) {
    static_assert(sizeof(float) == sizeof(uint32_t), "MTP state requires 32-bit float");

    data.clear();
    if (pending_h.empty() || pending_h.size() > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const size_t payload_size = pending_h.size() * sizeof(float);
    if (payload_size > std::numeric_limits<size_t>::max() - HEADER_SIZE) {
        return false;
    }

    data.resize(HEADER_SIZE + payload_size);
    write_u32(data, 0, MAGIC);
    write_u32(data, 4, VERSION);
    write_u32(data, 8, (uint32_t) pending_h.size());
    std::memcpy(data.data() + HEADER_SIZE, pending_h.data(), payload_size);
    return true;
}

inline bool decode(const std::vector<uint8_t> & data, size_t n_embd, std::vector<float> & pending_h) {
    static_assert(sizeof(float) == sizeof(uint32_t), "MTP state requires 32-bit float");

    pending_h.clear();
    if (n_embd == 0 || n_embd > std::numeric_limits<uint32_t>::max() || data.size() < HEADER_SIZE) {
        return false;
    }
    if (read_u32(data, 0) != MAGIC || read_u32(data, 4) != VERSION || read_u32(data, 8) != n_embd) {
        return false;
    }

    const size_t payload_size = n_embd * sizeof(float);
    if (data.size() != HEADER_SIZE + payload_size) {
        return false;
    }

    pending_h.resize(n_embd);
    std::memcpy(pending_h.data(), data.data() + HEADER_SIZE, payload_size);
    return true;
}

} // namespace common_speculative_mtp_state
