import os

import pytest

from utils import *


server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.offline = False
    server.n_slots = 1
    server.server_port = 18081
    server.n_predict = 8
    server.temperature = 0.0
    server.cache_ram = 0
    server.cache_disk = str(tmp_path)
    server.cache_disk_max = 64
    server.cache_disk_block = 8


def request(prompt):
    return server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
    })


def test_cache_disk_restores_prefix_after_restart():
    prefix = "The quick brown fox jumps over the lazy dog. " * 12

    server.start(timeout_seconds=240)
    cold = request(prefix + "First ending.")
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    names = os.listdir(cache_disk)
    assert any(name.endswith(".bin") for name in names)
    assert any(name.endswith(".ckpt") for name in names)
    assert any(name.endswith(".meta") for name in names)

    server.start(timeout_seconds=240)
    warm = request(prefix + "Second ending.")
    assert warm.status_code == 200
    assert warm.body["timings"]["cache_n"] > 0
    assert warm.body["timings"]["prompt_n"] < cold_n


def test_cache_disk_corrupt_target_falls_back_to_prefill():
    prefix = "A durable prefix for a corrupt disk entry. " * 12
    prompt = prefix + "Stable ending."

    server.start(timeout_seconds=240)
    cold = request(prompt)
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    for name in os.listdir(cache_disk):
        if name.endswith(".bin"):
            with open(os.path.join(cache_disk, name), "wb") as stream:
                stream.write(b"corrupt")

    server.start(timeout_seconds=240)
    fallback = request(prompt)
    assert fallback.status_code == 200
    assert fallback.body["timings"]["cache_n"] == 0
    assert fallback.body["timings"]["prompt_n"] >= cold_n - 2
    server.stop()

    server.start(timeout_seconds=240)
    repaired = request(prompt)
    assert repaired.status_code == 200
    assert repaired.body["timings"]["cache_n"] > 0


@pytest.mark.skipif(os.name == "nt", reason="symlink policy is POSIX-only")
def test_cache_disk_symlink_target_falls_back_and_repairs(tmp_path):
    prefix = "A durable prefix for a symlinked disk entry. " * 12
    prompt = prefix + "Stable ending."

    server.start(timeout_seconds=240)
    cold = request(prompt)
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    target = next(os.path.join(cache_disk, name) for name in os.listdir(cache_disk) if name.endswith(".bin"))
    os.remove(target)
    os.symlink("/etc/passwd", target)

    server.start(timeout_seconds=240)
    fallback = request(prompt)
    assert fallback.status_code == 200
    assert fallback.body["timings"]["cache_n"] == 0
    assert fallback.body["timings"]["prompt_n"] >= cold_n - 2
    server.stop()

    assert not os.path.islink(target)
    server.start(timeout_seconds=240)
    repaired = request(prompt)
    assert repaired.status_code == 200
    assert repaired.body["timings"]["cache_n"] > 0


def test_cache_disk_missing_checkpoint_falls_back_to_prefill():
    prefix = "A durable prefix with a missing checkpoint. " * 12

    server.start(timeout_seconds=240)
    cold = request(prefix + "First ending.")
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    for name in os.listdir(cache_disk):
        if name.endswith(".ckpt"):
            os.remove(os.path.join(cache_disk, name))

    server.start(timeout_seconds=240)
    fallback = request(prefix + "Second ending.")
    assert fallback.status_code == 200
    assert fallback.body["timings"]["cache_n"] == 0
    assert fallback.body["timings"]["prompt_n"] >= cold_n - 2


def test_cache_disk_corrupt_checkpoint_falls_back_to_prefill():
    prefix = "A durable prefix with a corrupt checkpoint. " * 12

    server.start(timeout_seconds=240)
    cold = request(prefix + "First ending.")
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    for name in os.listdir(cache_disk):
        if name.endswith(".ckpt"):
            with open(os.path.join(cache_disk, name), "wb") as stream:
                stream.write(b"corrupt")

    server.start(timeout_seconds=240)
    fallback = request(prefix + "Second ending.")
    assert fallback.status_code == 200
    assert fallback.body["timings"]["cache_n"] == 0
    assert fallback.body["timings"]["prompt_n"] >= cold_n - 2


def test_cache_disk_corrupt_metadata_falls_back_to_prefill():
    prefix = "A durable prefix with corrupt metadata. " * 12

    server.start(timeout_seconds=240)
    cold = request(prefix + "First ending.")
    assert cold.status_code == 200
    cold_n = cold.body["timings"]["prompt_n"]
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    for name in os.listdir(cache_disk):
        if name.endswith(".meta"):
            with open(os.path.join(cache_disk, name), "wb") as stream:
                stream.write(b"corrupt")

    server.start(timeout_seconds=240)
    fallback = request(prefix + "Second ending.")
    assert fallback.status_code == 200
    assert fallback.body["timings"]["cache_n"] == 0
    assert fallback.body["timings"]["prompt_n"] >= cold_n - 2


def test_cache_disk_disabled_creates_no_files(tmp_path):
    server.cache_disk = None
    server.start(timeout_seconds=240)
    result = request("Disk caching is disabled. " * 12)
    assert result.status_code == 200
    server.stop()
    assert os.listdir(tmp_path) == []


def test_cache_hybrid_ram_then_disk_reuse():
    prefix = "A shared hybrid cache prefix. " * 16
    server.cache_ram = 64
    server.kv_unified = True
    server.n_slots = 2

    server.start(timeout_seconds=240)
    cold = server.make_request("POST", "/completion", data={
        "prompt": prefix + "First ending.",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert cold.status_code == 200

    distractor = server.make_request("POST", "/completion", data={
        "prompt": "A separate task for the second slot. " * 8,
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert distractor.status_code == 200

    ram = request(prefix + "Second ending.")
    assert ram.status_code == 200
    assert ram.body["timings"]["cache_n"] > 0
    server.stop()

    server.start(timeout_seconds=240)
    disk = request(prefix + "Third ending.")
    assert disk.status_code == 200
    assert disk.body["timings"]["cache_n"] > 0


def test_cache_disk_startup_removes_orphan_components(tmp_path):
    for suffix in (".bin", ".dft", ".ckpt"):
        with open(tmp_path / ("cache-orphan" + suffix), "wb") as stream:
            stream.write(b"orphan")

    server.start(timeout_seconds=240)
    server.stop()
    assert not any(name.startswith("cache-orphan") for name in os.listdir(tmp_path))


def test_cache_disk_max_removes_oversized_snapshot():
    server.cache_disk_max = 1
    server.start(timeout_seconds=240)
    result = request("Large enough cache entry. " * 20)
    assert result.status_code == 200
    server.stop()

    cache_disk = server.cache_disk
    assert cache_disk is not None
    assert sum(os.path.getsize(os.path.join(cache_disk, name)) for name in os.listdir(cache_disk)) <= 1024 * 1024
