import threading
import time

import pytest

from backend.services.embedding_status_cache import EmbeddingStatusCache


def test_concurrent_callers_share_one_build():
    cache = EmbeddingStatusCache()
    key = ("/music", True, "sig-1")
    started = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def build():
        nonlocal calls
        with calls_lock:
            calls += 1
        started.set()
        assert release.wait(5)
        return [{"path": "a.mp3"}]

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(cache.get_or_build_track_infos(key, build))
        )
        for _ in range(4)
    ]
    threads[0].start()
    assert started.wait(5)
    for t in threads[1:]:
        t.start()
    time.sleep(0.1)
    release.set()
    for t in threads:
        t.join(5)
        assert not t.is_alive()

    assert calls == 1
    assert len(results) == 4
    assert all(r == results[0] for r in results)

    # Served from the LRU afterwards without rebuilding.
    assert cache.get_or_build_track_infos(key, build) == results[0]
    assert calls == 1


def test_new_signature_rebuilds():
    cache = EmbeddingStatusCache()
    calls = []

    def build(value):
        def _build():
            calls.append(value)
            return [{"path": f"{value}.mp3"}]
        return _build

    first = cache.get_or_build_track_infos(("/music", True, "sig-old"), build("old"))
    second = cache.get_or_build_track_infos(("/music", True, "sig-new"), build("new"))

    assert first == [{"path": "old.mp3"}]
    assert second == [{"path": "new.mp3"}]
    assert calls == ["old", "new"]

    # The old signature entry is still cached.
    assert cache.get_or_build_track_infos(("/music", True, "sig-old"), build("old")) == first
    assert calls == ["old", "new"]


def test_failed_build_is_not_cached_and_clears_inflight():
    cache = EmbeddingStatusCache()
    key = ("/music", True, "sig-1")
    started = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def failing_build():
        nonlocal calls
        with calls_lock:
            calls += 1
        started.set()
        assert release.wait(5)
        raise RuntimeError("boom")

    errors = []

    def call():
        try:
            cache.get_or_build_track_infos(key, failing_build)
        except RuntimeError as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=call), threading.Thread(target=call)]
    threads[0].start()
    assert started.wait(5)
    threads[1].start()
    time.sleep(0.1)
    release.set()
    for t in threads:
        t.join(5)
        assert not t.is_alive()

    assert calls == 1
    assert errors == ["boom", "boom"]
    assert cache.get_track_infos(key) is None

    # In-flight entry was cleared, so the next call retries.
    result = cache.get_or_build_track_infos(key, lambda: [{"path": "ok.mp3"}])
    assert result == [{"path": "ok.mp3"}]
    assert cache.get_or_build_track_infos(key, lambda: pytest.fail("should be cached")) == result
