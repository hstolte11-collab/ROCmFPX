#include "../tools/server/server-task.h"

#include <cstdint>

#define CHECK(condition) do { if (!(condition)) { return __LINE__; } } while (false)

int main() {
    server_prompt_data data;
    data.main = std::vector<uint8_t>(3, 1);
    data.drft = std::vector<uint8_t>(5, 2);
    data.spec = std::vector<uint8_t>(7, 3);

    CHECK(data.size() == 15);

    server_prompt_cache cache(64, 1024);
    server_prompt prompt;
    server_prompt_cache_state * state = cache.alloc(prompt, 3, 5, 7);
    CHECK(state != nullptr);
    CHECK(state->data.main.size() == 3);
    CHECK(state->data.drft.size() == 5);
    CHECK(state->data.spec.size() == 7);
    CHECK(state->size() == 15);

    server_prompt empty_prompt;
    server_tokens empty_tokens;
    std::vector<uint8_t> restored_spec = { 99 };
    bool cache_hit = true;
    CHECK(cache.load(empty_prompt, empty_tokens, nullptr, nullptr, 0, restored_spec, cache_hit));
    CHECK(!cache_hit);
    CHECK(restored_spec.empty());
    return 0;
}
