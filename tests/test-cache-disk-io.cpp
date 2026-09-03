#include "../tools/server/server-cache-disk-io.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <list>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#define CHECK(condition) do { if (!(condition)) { return __LINE__; } } while (false)

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("qwen-cache-disk-io-" + std::to_string(nonce));
    std::filesystem::create_directory(dir);

    const auto meta_path = (dir / "entry.meta").string();
    const auto ckpt_path = (dir / "entry.ckpt").string();
    const auto identity_path = (dir / "identity.bin").string();

#if !defined(_WIN32)
    CHECK(chmod(dir.c_str(), 0700) == 0);
    CHECK(server_cache_disk::directory_is_secure(dir.string()));
    CHECK(chmod(dir.c_str(), 0770) == 0);
    CHECK(!server_cache_disk::directory_is_secure(dir.string()));
    CHECK(chmod(dir.c_str(), 0700) == 0);
    CHECK(server_cache_disk::directory_is_secure(dir.string()));
#endif

    {
        server_cache_disk::file_lock first(dir.string());
        CHECK(first.valid());
        server_cache_disk::file_lock second(dir.string());
#if !defined(_WIN32)
        CHECK(!second.valid());
#endif
    }

    {
        std::ofstream stream(identity_path, std::ios::binary | std::ios::trunc);
        stream.write("a", 1);
    }
    const uint64_t identity_first = server_cache_disk::hash_file(0, identity_path);
    {
        std::ofstream stream(identity_path, std::ios::binary | std::ios::app);
        stream.write("b", 1);
    }
    const uint64_t identity_second = server_cache_disk::hash_file(0, identity_path);
    CHECK(identity_first != identity_second);

    server_cache_disk::fingerprint fp;
    fp.build = 1;
    fp.model = 2;
    fp.draft = 3;
    fp.ple = 4;
    fp.profile = 5;
    fp.n_ctx_requested = 65536;
    fp.cache_k = 8;
    fp.cache_v = 8;
    fp.block = 256;
    fp.n_max = 4;

    const llama_tokens tokens = { 1, 2, 3, 4, 5 };
    const auto block_hashes = server_cache_disk::block_hashes(tokens, 2, 99);
    CHECK(block_hashes.size() == 2);
    CHECK(block_hashes == server_cache_disk::block_hashes(tokens, 2, 99));
    CHECK(block_hashes != server_cache_disk::block_hashes(tokens, 2, 100));
    CHECK(server_cache_disk::block_hashes(tokens, 0, 99).empty());

    CHECK(server_cache_disk::meta_write(meta_path, fp, tokens, true, true));

    server_cache_disk::fingerprint loaded_fp;
    llama_tokens loaded_tokens;
    bool has_draft = false;
    bool has_spec = false;
    CHECK(server_cache_disk::meta_read(meta_path, loaded_fp, loaded_tokens, has_draft, has_spec));
    CHECK(loaded_fp == fp);
    CHECK(loaded_tokens == tokens);
    CHECK(has_draft);
    CHECK(has_spec);

#if !defined(_WIN32)
    const auto meta_link = (dir / "entry-link.meta").string();
    std::filesystem::create_symlink(meta_path, meta_link);
    CHECK(!server_cache_disk::regular_file_nofollow(meta_link));
    CHECK(!server_cache_disk::meta_read(meta_link, loaded_fp, loaded_tokens, has_draft, has_spec));
#endif

    loaded_tokens = { 99 };
    CHECK(!server_cache_disk::meta_read(meta_path, loaded_fp, loaded_tokens, has_draft, has_spec, 8));
    CHECK(loaded_tokens.empty());

    common_prompt_checkpoint checkpoint;
    checkpoint.n_tokens = 4;
    checkpoint.pos_min = 3;
    checkpoint.pos_max = 3;
    checkpoint.data_tgt = { 10, 11 };
    checkpoint.data_dft = { 12, 13 };
    checkpoint.data_spec = { 14, 15 };
    std::list<common_prompt_checkpoint> checkpoints = { checkpoint };
    const std::vector<uint8_t> current_spec = { 21, 22, 23 };
    CHECK(server_cache_disk::checkpoint_write(ckpt_path, current_spec, checkpoints));

    std::vector<uint8_t> loaded_spec;
    std::list<common_prompt_checkpoint> loaded_checkpoints;
    CHECK(server_cache_disk::checkpoint_read(ckpt_path, loaded_spec, loaded_checkpoints));
    CHECK(loaded_spec == current_spec);
    CHECK(loaded_checkpoints.size() == 1);
    CHECK(loaded_checkpoints.front().n_tokens == checkpoint.n_tokens);
    CHECK(loaded_checkpoints.front().data_tgt == checkpoint.data_tgt);
    CHECK(loaded_checkpoints.front().data_dft == checkpoint.data_dft);
    CHECK(loaded_checkpoints.front().data_spec == checkpoint.data_spec);

#if !defined(_WIN32)
    const auto ckpt_link = (dir / "entry-link.ckpt").string();
    std::filesystem::create_symlink(ckpt_path, ckpt_link);
    CHECK(!server_cache_disk::regular_file_nofollow(ckpt_link));
    CHECK(!server_cache_disk::checkpoint_read(ckpt_link, loaded_spec, loaded_checkpoints));
#endif

    loaded_spec = { 99 };
    loaded_checkpoints = { checkpoint };
    CHECK(!server_cache_disk::checkpoint_read(ckpt_path, loaded_spec, loaded_checkpoints, 16));
    CHECK(loaded_spec.empty());
    CHECK(loaded_checkpoints.empty());

    {
        std::ofstream stream(ckpt_path, std::ios::binary | std::ios::trunc);
        stream.write("bad", 3);
    }
    loaded_spec = { 99 };
    loaded_checkpoints = { checkpoint };
    CHECK(!server_cache_disk::checkpoint_read(ckpt_path, loaded_spec, loaded_checkpoints));
    CHECK(loaded_spec.empty());
    CHECK(loaded_checkpoints.empty());

    std::filesystem::remove_all(dir);
    return 0;
}
