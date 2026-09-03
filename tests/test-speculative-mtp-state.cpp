#include "../common/speculative-mtp-state.h"

#include <cstdint>
#include <cstring>
#include <vector>

#define CHECK(condition) do { if (!(condition)) { return __LINE__; } } while (false)

int main() {
    const std::vector<float> source = { 0.0f, -0.0f, 1.25f, -3.5f, 65504.0f };

    std::vector<uint8_t> encoded;
    CHECK(common_speculative_mtp_state::encode(source, encoded));
    CHECK(!encoded.empty());

    std::vector<float> decoded;
    CHECK(common_speculative_mtp_state::decode(encoded, source.size(), decoded));
    CHECK(decoded.size() == source.size());
    CHECK(std::memcmp(decoded.data(), source.data(), source.size() * sizeof(float)) == 0);

    {
        auto bad = encoded;
        bad[0] ^= 0xff;
        decoded = { 42.0f };
        CHECK(!common_speculative_mtp_state::decode(bad, source.size(), decoded));
        CHECK(decoded.empty());
    }

    {
        auto bad = encoded;
        bad[4] += 1;
        decoded = { 42.0f };
        CHECK(!common_speculative_mtp_state::decode(bad, source.size(), decoded));
        CHECK(decoded.empty());
    }

    {
        decoded = { 42.0f };
        CHECK(!common_speculative_mtp_state::decode(encoded, source.size() + 1, decoded));
        CHECK(decoded.empty());
    }

    {
        auto bad = encoded;
        bad.pop_back();
        decoded = { 42.0f };
        CHECK(!common_speculative_mtp_state::decode(bad, source.size(), decoded));
        CHECK(decoded.empty());
    }

    {
        std::vector<uint8_t> empty_encoded;
        CHECK(!common_speculative_mtp_state::encode({}, empty_encoded));
        CHECK(empty_encoded.empty());
    }

    return 0;
}
