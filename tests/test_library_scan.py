"""Contract test for the /api/library/stream SSE progress payload."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from backend.services.library_scan import emit_scan_progress_events


def test_scan_progress_events_emit_batched_tracks_shape():
    events: list[dict] = []
    paths = ["a.mp3", "b.mp3", "c.mp3"]

    def read_fn(path: str) -> dict:
        return {"path": path, "filename": path}

    def track_from_read(path: str, read: dict, **_kw) -> dict:
        return {"path": path, "filename": read["filename"], "title": ""}

    with ThreadPoolExecutor(max_workers=1) as ex:
        emit_scan_progress_events(
            paths,
            read_fn=read_fn,
            executor=ex,
            track_from_read=track_from_read,
            emit=events.append,
            chunk_size=2,
        )

    assert [e["type"] for e in events] == ["progress", "progress", "done"]
    first, second = events[0], events[1]
    assert first["done"] == 2
    assert first["total"] == 3
    # The frontend reads `tracks` (a batch), not a per-track `track` field.
    assert [t["path"] for t in first["tracks"]] == ["a.mp3", "b.mp3"]
    assert second["done"] == 3
    assert [t["path"] for t in second["tracks"]] == ["c.mp3"]
