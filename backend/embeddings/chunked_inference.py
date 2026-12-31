"""Bounded decode-ahead and split-retry helpers for GPU batch stages.

Decoding is CPU-bound and independent of the accelerator, so the next excerpt
chunk can be decoded on a helper thread while the current chunk's forward runs
under the shared ``inference_lock``. The queue is bounded to a couple of chunks
so prefetch memory stays small. A failed forward is retried by halving the
chunk recursively down to one item, so one bad excerpt does not drop the whole
chunk, while ordering and final failure reporting stay deterministic.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

_PREFETCH_CHUNKS = 2
_ERROR_SENTINEL = object()


def _put_bounded(
    q: queue.Queue, stop: threading.Event, item: object
) -> bool:
    while not stop.is_set():
        try:
            q.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def iter_decoded_chunks(
    paths: Sequence[str],
    decode_track: Callable[[str], tuple[list[T], str | None]],
    *,
    max_batch: int,
    on_warning: Callable[[str, str], None] | None = None,
    prefetch_chunks: int = _PREFETCH_CHUNKS,
) -> Iterator[list[tuple[str, T]]]:
    """Yield chunks of ``(path, item)`` decoded ahead on a helper thread.

    Items are chunked exactly as flattening every track's items and slicing by
    ``max_batch``, preserving order and chunk boundaries. ``decode_track`` returns
    ``(items, warning)``; ``on_warning(path, message)`` runs on the helper thread
    and the helper is joined before this iterator returns, so callers observing
    warnings after iteration finishes see all of them.
    """
    max_batch = max(1, int(max_batch))
    q: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch_chunks)))
    stop = threading.Event()

    def _producer() -> None:
        try:
            pending: list[tuple[str, T]] = []
            for path in paths:
                if stop.is_set():
                    return
                items, warn = decode_track(path)
                if warn and on_warning:
                    on_warning(path, warn)
                pending.extend((path, item) for item in items)
                while len(pending) >= max_batch:
                    chunk = pending[:max_batch]
                    del pending[:max_batch]
                    if not _put_bounded(q, stop, chunk):
                        return
            if pending and not _put_bounded(q, stop, pending):
                return
            _put_bounded(q, stop, _ERROR_SENTINEL)  # end marker
        except BaseException as e:  # propagate decode failures to the consumer
            _put_bounded(q, stop, (_ERROR_SENTINEL, e))

    thread = threading.Thread(
        target=_producer, daemon=True, name="trackspace-decode-ahead"
    )
    thread.start()
    try:
        while True:
            item = q.get()
            if item is _ERROR_SENTINEL:
                return
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and item[0] is _ERROR_SENTINEL
            ):
                raise item[1]
            yield item
    finally:
        stop.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=2.0)


def run_chunks_with_split_retry(
    items: Sequence[T],
    run: Callable[[list[T]], R],
    *,
    max_batch: int,
    on_error: Callable[[list[T], Exception], None],
) -> list[tuple[list[T], R]]:
    """Run chunks of *items*, halving any failed chunk and retrying recursively.

    Returns successful ``(chunk, result)`` pairs in original order. When a
    single-item chunk still fails ``on_error(chunk, exc)`` is called and that
    item is dropped (matching the old skip-and-log behaviour, without losing the
    rest of the chunk).
    """
    max_batch = max(1, int(max_batch))
    succeeded: list[tuple[list[T], R]] = []

    def _attempt(chunk: list[T]) -> None:
        try:
            result = run(chunk)
        except Exception as e:
            if len(chunk) <= 1:
                on_error(chunk, e)
                return
            mid = len(chunk) // 2
            _attempt(chunk[:mid])
            _attempt(chunk[mid:])
            return
        succeeded.append((chunk, result))

    for start in range(0, len(items), max_batch):
        _attempt(list(items[start : start + max_batch]))
    return succeeded
