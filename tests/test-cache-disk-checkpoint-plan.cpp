#include "../tools/server/server-cache-disk.h"

#include <cstdint>
#include <list>
#include <vector>

#define CHECK(condition) do { if (!(condition)) { return __LINE__; } } while (false)

struct fake_checkpoint {
    int64_t n_tokens;
    int32_t pos_min;
    int32_t pos_max;
    std::vector<uint8_t> data_tgt;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
};

static fake_checkpoint make_checkpoint(
        int64_t n_tokens,
        int32_t pos_min,
        int32_t pos_max,
        bool has_target = true,
        bool has_draft = true,
        bool has_spec = true) {
    return {
        n_tokens,
        pos_min,
        pos_max,
        has_target ? std::vector<uint8_t>{1} : std::vector<uint8_t>{},
        has_draft ? std::vector<uint8_t>{1} : std::vector<uint8_t>{},
        has_spec ? std::vector<uint8_t>{1} : std::vector<uint8_t>{},
    };
}

int main() {
    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27105, 27104, 27104),
            make_checkpoint(27282, 27281, 27281),
            make_checkpoint(27794, 27793, 27793),
        };
        const auto plan = server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 0, 256, true, true);
        CHECK(plan.has_value());
        CHECK(plan->checkpoint->n_tokens == 27282);
        CHECK(plan->n_restore == 27282);
    }

    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27282, 27281, 27281, true, false, true),
        };
        CHECK(!server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 0, 256, true, true));
    }

    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27282, 27281, 27281, true, true, false),
        };
        CHECK(!server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 0, 256, true, true));
        CHECK(server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 0, 256, true, false));
    }

    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27282, 27281, 27281),
        };
        CHECK(!server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 27100, 256, true, true));
    }

    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27105, -1, -1),
            make_checkpoint(27282, 27281, 28000),
            make_checkpoint(27794, 27793, 27793),
        };
        CHECK(!server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 0, 256, false, false));
    }

    {
        std::list<fake_checkpoint> checkpoints = {
            make_checkpoint(27648, 27647, 27647),
        };
        const auto plan = server_cache_disk::select_checkpoint_plan(checkpoints, 27648, 27392, 256, true, true);
        CHECK(plan.has_value());
        CHECK(plan->n_restore == 27648);
    }

    return 0;
}
