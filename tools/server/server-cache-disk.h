#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace server_cache_disk {

template <typename Checkpoint>
struct checkpoint_plan {
    const Checkpoint * checkpoint;
    int64_t n_restore;
};

template <typename Container>
auto select_checkpoint_plan(
        const Container & checkpoints,
        int64_t n_keep,
        int64_t n_keep_memory,
        int64_t block,
        bool need_draft,
        bool need_spec)
        -> std::optional<checkpoint_plan<typename Container::value_type>> {
    using checkpoint_type = typename Container::value_type;

    if (n_keep <= 0 || n_keep_memory < 0 || block <= 0) {
        return std::nullopt;
    }

    const checkpoint_type * selected = nullptr;
    int64_t selected_n_restore = 0;
    const int64_t n_min_restore = n_keep_memory + block;

    for (const auto & checkpoint : checkpoints) {
        if (checkpoint.data_tgt.empty() ||
                (need_draft && checkpoint.data_dft.empty()) ||
                (need_spec && checkpoint.data_spec.empty())) {
            continue;
        }
        if (checkpoint.n_tokens <= 0 || checkpoint.n_tokens > n_keep) {
            continue;
        }
        if (checkpoint.pos_min < 0 || checkpoint.pos_max < 0 || checkpoint.pos_min > checkpoint.pos_max) {
            continue;
        }

        const int64_t pos_next = std::max<int64_t>((int64_t) checkpoint.pos_min + 1, checkpoint.pos_max);
        if (pos_next <= 0 || pos_next > n_keep || checkpoint.n_tokens > pos_next) {
            continue;
        }

        const int64_t n_restore = checkpoint.n_tokens;
        if (n_restore < n_min_restore || n_restore <= selected_n_restore) {
            continue;
        }

        selected = &checkpoint;
        selected_n_restore = n_restore;
    }

    if (selected == nullptr) {
        return std::nullopt;
    }

    return checkpoint_plan<checkpoint_type>{selected, selected_n_restore};
}

} // namespace server_cache_disk
