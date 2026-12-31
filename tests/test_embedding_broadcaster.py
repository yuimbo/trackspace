"""EmbeddingBroadcaster pub/sub behaviour for slow subscribers."""

from __future__ import annotations

import queue

from backend.services.embedding_broadcaster import EmbeddingBroadcaster


def test_full_subscriber_drops_oldest_and_stays_subscribed():
    b = EmbeddingBroadcaster()
    q = b.subscribe(maxsize=2)
    b.publish({"n": 1})
    b.publish({"n": 2})
    b.publish({"n": 3})

    # The subscriber stays registered and keeps receiving events.
    b.publish({"n": 4})

    got = []
    while True:
        try:
            got.append(q.get_nowait())
        except queue.Empty:
            break
    assert got == [{"n": 3}, {"n": 4}]


def test_unsubscribe_stops_delivery():
    b = EmbeddingBroadcaster()
    q = b.subscribe(maxsize=2)
    b.unsubscribe(q)
    b.publish({"n": 1})
    assert q.empty()
