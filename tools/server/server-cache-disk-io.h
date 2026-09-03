#pragma once

#include "common.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <list>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace server_cache_disk {

static constexpr uint32_t META_MAGIC = 0x43444b4c;
static constexpr uint32_t META_VERSION = 3;
static constexpr uint32_t CHECKPOINT_MAGIC = 0x5043444c;
static constexpr uint32_t CHECKPOINT_VERSION = 2;
static constexpr uint64_t META_READ_MAX = 64ull * 1024 * 1024;
static constexpr uint64_t CHECKPOINT_READ_MAX = 8ull * 1024 * 1024 * 1024;

inline bool regular_file_nofollow(const std::string & path) {
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(path, ec);
    return !ec && std::filesystem::is_regular_file(status) && !std::filesystem::is_symlink(status);
}

inline bool directory_is_secure(const std::string & path) {
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(path, ec);
    if (ec || !std::filesystem::is_directory(status) || std::filesystem::is_symlink(status)) {
        return false;
    }
#if !defined(_WIN32)
    struct stat st;
    if (lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) {
        return false;
    }
    if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        return false;
    }
#endif
    return true;
}

class file_lock {
public:
    explicit file_lock(const std::string & directory) {
#if defined(_WIN32)
        (void) directory;
        locked = true;
#else
        const std::string path = (std::filesystem::path(directory) / ".cache.lock").string();
        fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0) {
            locked = true;
        }
#endif
    }

    ~file_lock() {
#if !defined(_WIN32)
        if (fd >= 0) {
            if (locked) {
                flock(fd, LOCK_UN);
            }
            close(fd);
        }
#endif
    }

    file_lock(const file_lock &) = delete;
    file_lock & operator=(const file_lock &) = delete;

    bool valid() const {
        return locked;
    }

private:
    bool locked = false;
#if !defined(_WIN32)
    int fd = -1;
#endif
};

struct fingerprint {
    uint64_t build = 0;
    uint64_t model = 0;
    uint64_t draft = 0;
    uint64_t ple = 0;
    uint64_t lora = 0;
    uint64_t rope = 0;
    uint64_t profile = 0;
    uint32_t n_vocab = 0;
    uint32_t n_ctx_requested = 0;
    uint32_t n_ctx_total = 0;
    uint32_t n_ctx_seq = 0;
    uint32_t cache_k = 0;
    uint32_t cache_v = 0;
    uint32_t cache_k_draft = 0;
    uint32_t cache_v_draft = 0;
    uint32_t swa_full = 0;
    uint32_t spec_types = 0;
    uint32_t block = 0;
    uint32_t seq_rm_tgt = 0;
    uint32_t seq_rm_dft = 0;
    uint32_t mmproj = 0;
    uint32_t n_parallel = 0;
    uint32_t kv_unified = 0;
    uint32_t n_max = 0;
    uint32_t p_min_bits = 0;
    uint32_t n_ctx_checkpoints = 0;
    uint32_t checkpoint_min_step = 0;

    bool operator==(const fingerprint & other) const {
        return build == other.build && model == other.model && draft == other.draft && ple == other.ple &&
            lora == other.lora && rope == other.rope && profile == other.profile && n_vocab == other.n_vocab &&
            n_ctx_requested == other.n_ctx_requested && n_ctx_total == other.n_ctx_total && n_ctx_seq == other.n_ctx_seq &&
            cache_k == other.cache_k && cache_v == other.cache_v && cache_k_draft == other.cache_k_draft &&
            cache_v_draft == other.cache_v_draft && swa_full == other.swa_full && spec_types == other.spec_types &&
            block == other.block && seq_rm_tgt == other.seq_rm_tgt && seq_rm_dft == other.seq_rm_dft &&
            mmproj == other.mmproj && n_parallel == other.n_parallel && kv_unified == other.kv_unified &&
            n_max == other.n_max && p_min_bits == other.p_min_bits && n_ctx_checkpoints == other.n_ctx_checkpoints &&
            checkpoint_min_step == other.checkpoint_min_step;
    }
};

inline uint64_t mix(uint64_t hash, uint32_t value) {
    hash ^= value;
    hash *= 0x100000001b3ULL;
    hash ^= hash >> 32;
    return hash;
}

inline uint64_t hash_string(const std::string & value) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (unsigned char c : value) {
        hash = mix(hash, c);
    }
    return hash;
}

inline uint64_t hash_u64(uint64_t hash, uint64_t value) {
    hash = mix(hash, (uint32_t) value);
    return mix(hash, (uint32_t) (value >> 32));
}

inline uint64_t hash_file(uint64_t hash, const std::string & path) {
    hash = hash_u64(hash, hash_string(path));
    if (path.empty()) {
        return hash;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (!ec) {
        hash = hash_u64(hash, size);
    }
    ec.clear();
    const auto time = std::filesystem::last_write_time(path, ec);
    if (!ec) {
        hash = hash_u64(hash, (uint64_t) time.time_since_epoch().count());
    }
    return hash;
}

inline std::vector<uint64_t> block_hashes(const llama_tokens & tokens, int block, uint64_t salt) {
    std::vector<uint64_t> hashes;
    if (block <= 0) {
        return hashes;
    }
    hashes.reserve(tokens.size() / (size_t) block);
    uint64_t hash = 0xcbf29ce484222325ULL ^ salt;
    for (size_t i = 0; i < tokens.size(); ++i) {
        hash = mix(hash, (uint32_t) tokens[i]);
        if ((i + 1) % (size_t) block == 0) {
            hashes.push_back(hash);
        }
    }
    return hashes;
}

template <typename T>
inline bool write_value(std::ofstream & stream, const T & value) {
    stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
    return stream.good();
}

template <typename T>
inline bool read_value(std::ifstream & stream, T & value) {
    return bool(stream.read(reinterpret_cast<char *>(&value), sizeof(value)));
}

inline bool write_fingerprint(std::ofstream & stream, const fingerprint & fp) {
    return
        write_value(stream, fp.build) && write_value(stream, fp.model) && write_value(stream, fp.draft) &&
        write_value(stream, fp.ple) && write_value(stream, fp.lora) && write_value(stream, fp.rope) &&
        write_value(stream, fp.profile) && write_value(stream, fp.n_vocab) && write_value(stream, fp.n_ctx_requested) &&
        write_value(stream, fp.n_ctx_total) && write_value(stream, fp.n_ctx_seq) && write_value(stream, fp.cache_k) &&
        write_value(stream, fp.cache_v) && write_value(stream, fp.cache_k_draft) && write_value(stream, fp.cache_v_draft) &&
        write_value(stream, fp.swa_full) && write_value(stream, fp.spec_types) && write_value(stream, fp.block) &&
        write_value(stream, fp.seq_rm_tgt) && write_value(stream, fp.seq_rm_dft) && write_value(stream, fp.mmproj) &&
        write_value(stream, fp.n_parallel) && write_value(stream, fp.kv_unified) && write_value(stream, fp.n_max) &&
        write_value(stream, fp.p_min_bits) && write_value(stream, fp.n_ctx_checkpoints) && write_value(stream, fp.checkpoint_min_step);
}

inline bool read_fingerprint(std::ifstream & stream, fingerprint & fp) {
    return
        read_value(stream, fp.build) && read_value(stream, fp.model) && read_value(stream, fp.draft) &&
        read_value(stream, fp.ple) && read_value(stream, fp.lora) && read_value(stream, fp.rope) &&
        read_value(stream, fp.profile) && read_value(stream, fp.n_vocab) && read_value(stream, fp.n_ctx_requested) &&
        read_value(stream, fp.n_ctx_total) && read_value(stream, fp.n_ctx_seq) && read_value(stream, fp.cache_k) &&
        read_value(stream, fp.cache_v) && read_value(stream, fp.cache_k_draft) && read_value(stream, fp.cache_v_draft) &&
        read_value(stream, fp.swa_full) && read_value(stream, fp.spec_types) && read_value(stream, fp.block) &&
        read_value(stream, fp.seq_rm_tgt) && read_value(stream, fp.seq_rm_dft) && read_value(stream, fp.mmproj) &&
        read_value(stream, fp.n_parallel) && read_value(stream, fp.kv_unified) && read_value(stream, fp.n_max) &&
        read_value(stream, fp.p_min_bits) && read_value(stream, fp.n_ctx_checkpoints) && read_value(stream, fp.checkpoint_min_step);
}

inline bool meta_write(const std::string & path, const fingerprint & fp, const llama_tokens & tokens, bool has_draft, bool has_spec) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    const uint32_t count = (uint32_t) tokens.size();
    const uint32_t draft = has_draft ? 1 : 0;
    const uint32_t spec = has_spec ? 1 : 0;
    if (!stream || tokens.size() > (1u << 28) || !write_value(stream, META_MAGIC) || !write_value(stream, META_VERSION) ||
            !write_fingerprint(stream, fp) || !write_value(stream, count) || !write_value(stream, draft) || !write_value(stream, spec)) {
        return false;
    }
    if (!tokens.empty()) {
        stream.write(reinterpret_cast<const char *>(tokens.data()), tokens.size() * sizeof(llama_token));
    }
    stream.flush();
    return stream.good();
}

inline bool meta_read(
        const std::string & path,
        fingerprint & fp,
        llama_tokens & tokens,
        bool & has_draft,
        bool & has_spec,
        uint64_t max_bytes = META_READ_MAX) {
    tokens.clear();
    has_draft = false;
    has_spec = false;
    if (!regular_file_nofollow(path)) {
        return false;
    }
    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec || max_bytes == 0 || file_size > max_bytes) {
        return false;
    }
    std::ifstream stream(path, std::ios::binary);
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t count = 0;
    uint32_t draft = 0;
    uint32_t spec = 0;
    if (!stream || !read_value(stream, magic) || !read_value(stream, version) || magic != META_MAGIC || version != META_VERSION ||
            !read_fingerprint(stream, fp) || !read_value(stream, count) || !read_value(stream, draft) || !read_value(stream, spec) ||
            count > (1u << 28) || draft > 1 || spec > 1) {
        return false;
    }
    tokens.resize(count);
    if (count > 0 && !stream.read(reinterpret_cast<char *>(tokens.data()), count * sizeof(llama_token))) {
        tokens.clear();
        return false;
    }
    if (stream.peek() != std::ifstream::traits_type::eof()) {
        tokens.clear();
        return false;
    }
    has_draft = draft != 0;
    has_spec = spec != 0;
    return true;
}

inline bool write_buffer(std::ofstream & stream, const std::vector<uint8_t> & data) {
    const uint64_t size = data.size();
    if (!write_value(stream, size)) {
        return false;
    }
    if (size > 0) {
        stream.write(reinterpret_cast<const char *>(data.data()), size);
    }
    return stream.good();
}

inline bool read_buffer(
        std::ifstream & stream,
        std::vector<uint8_t> & data,
        uint64_t & remaining,
        uint64_t max_bytes) {
    uint64_t size = 0;
    if (remaining < sizeof(size) || !read_value(stream, size)) {
        return false;
    }
    remaining -= sizeof(size);
    if (size > remaining || size > max_bytes) {
        return false;
    }
    data.resize(size);
    if (size > 0 && !stream.read(reinterpret_cast<char *>(data.data()), size)) {
        return false;
    }
    remaining -= size;
    return true;
}

inline bool checkpoint_write(
        const std::string & path,
        const std::vector<uint8_t> & current_spec,
        const std::list<common_prompt_checkpoint> & checkpoints) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    const uint32_t count = (uint32_t) checkpoints.size();
    if (!stream || count > 1024 || !write_value(stream, CHECKPOINT_MAGIC) || !write_value(stream, CHECKPOINT_VERSION) ||
            !write_value(stream, count) || !write_buffer(stream, current_spec)) {
        return false;
    }
    for (const auto & checkpoint : checkpoints) {
        if (!write_value(stream, checkpoint.n_tokens) || !write_value(stream, checkpoint.pos_min) ||
                !write_value(stream, checkpoint.pos_max) || !write_buffer(stream, checkpoint.data_tgt) ||
                !write_buffer(stream, checkpoint.data_dft) || !write_buffer(stream, checkpoint.data_spec)) {
            return false;
        }
    }
    stream.flush();
    return stream.good();
}

inline bool checkpoint_read(
        const std::string & path,
        std::vector<uint8_t> & current_spec,
        std::list<common_prompt_checkpoint> & checkpoints,
        uint64_t max_bytes = CHECKPOINT_READ_MAX) {
    current_spec.clear();
    checkpoints.clear();
    if (!regular_file_nofollow(path)) {
        return false;
    }
    std::error_code ec;
    uint64_t remaining = std::filesystem::file_size(path, ec);
    if (ec || max_bytes == 0 || remaining > max_bytes || remaining < 3 * sizeof(uint32_t) + sizeof(uint64_t)) {
        return false;
    }
    std::ifstream stream(path, std::ios::binary);
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t count = 0;
    if (!stream || !read_value(stream, magic) || !read_value(stream, version) || !read_value(stream, count) ||
            magic != CHECKPOINT_MAGIC || version != CHECKPOINT_VERSION || count > 1024) {
        return false;
    }
    remaining -= 3 * sizeof(uint32_t);
    std::vector<uint8_t> loaded_spec;
    if (!read_buffer(stream, loaded_spec, remaining, max_bytes)) {
        return false;
    }
    std::list<common_prompt_checkpoint> loaded;
    for (uint32_t i = 0; i < count; ++i) {
        common_prompt_checkpoint checkpoint;
        checkpoint.id_task = -1;
        const uint64_t fixed = sizeof(checkpoint.n_tokens) + sizeof(checkpoint.pos_min) + sizeof(checkpoint.pos_max);
        if (remaining < fixed || !read_value(stream, checkpoint.n_tokens) || !read_value(stream, checkpoint.pos_min) ||
                !read_value(stream, checkpoint.pos_max)) {
            return false;
        }
        remaining -= fixed;
        if (!read_buffer(stream, checkpoint.data_tgt, remaining, max_bytes) ||
                !read_buffer(stream, checkpoint.data_dft, remaining, max_bytes) ||
                !read_buffer(stream, checkpoint.data_spec, remaining, max_bytes)) {
            return false;
        }
        loaded.push_back(std::move(checkpoint));
    }
    if (remaining != 0 || stream.peek() != std::ifstream::traits_type::eof()) {
        return false;
    }
    current_spec = std::move(loaded_spec);
    checkpoints = std::move(loaded);
    return true;
}

} // namespace server_cache_disk
