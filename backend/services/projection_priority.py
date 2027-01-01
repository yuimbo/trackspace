"""Give user-requested projections priority over the background layout prefetch.

The layout prefetch runs t-SNE fits for lenses the user is not looking at. A fit is
seconds long and holds the shared accelerator lock, so without a gate a lens switch could
wait behind several prefetched fits (the "never-ending computing layout" case).

This gate serialises projection fits and lets a waiting user request run before any further
prefetch starts. A prefetch already mid-fit is not interruptible, so a user request waits at
most one fit; the prefetch then yields until the user is done.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


class ProjectionSuperseded(Exception):
    """A disposable (draft) projection was superseded before it finished."""


_cond = threading.Condition()
#: Requests waiting to run (user only; a prefetch waits without counting as a request).
_user_waiting = 0
_user_active = False
_prefetch_active = False


@contextmanager
def user_projection(cancel_event: threading.Event | None = None) -> Iterator[None]:
    """Hold the projection slot for a user-requested fit.

    ``cancel_event`` lets a disposable draft request give up while it is still
    waiting for the slot instead of occupying it (and a worker) after a full
    request for the same view has already superseded it.
    """
    global _user_waiting, _user_active
    with _cond:
        if cancel_event is not None and cancel_event.is_set():
            raise ProjectionSuperseded()
        _user_waiting += 1
        try:
            while _user_active or _prefetch_active:
                if cancel_event is not None and cancel_event.is_set():
                    raise ProjectionSuperseded()
                _cond.wait(timeout=0.05 if cancel_event is not None else None)
        except BaseException:
            _user_waiting -= 1
            _cond.notify_all()
            raise
        _user_waiting -= 1
        _user_active = True
    try:
        yield
    finally:
        with _cond:
            _user_active = False
            _cond.notify_all()


@contextmanager
def prefetch_projection() -> Iterator[None]:
    """Hold the projection slot for a background fit, yielding to user requests."""
    global _prefetch_active
    with _cond:
        while _user_active or _user_waiting > 0 or _prefetch_active:
            _cond.wait()
        _prefetch_active = True
    try:
        yield
    finally:
        with _cond:
            _prefetch_active = False
            _cond.notify_all()


class ProjectionSlot:
    """A lazily acquired projection slot shared by a sequence of fits.

    A 3-D request fits the same lens's 2-D reference and then the 3-D layout.
    Holding one slot across the pair keeps a prefetch from sneaking between them
    and serialises the pair as one user action. Acquisition is lazy so a cached
    layout still returns without waiting for the slot.
    """

    def __init__(
        self,
        *,
        user: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._user = user
        self._cancel_event = cancel_event
        self._cm: Any = None

    def acquire(self) -> None:
        if self._cm is None:
            if self._user and self._cancel_event is not None:
                cm = user_projection(cancel_event=self._cancel_event)
            else:
                cm = user_projection() if self._user else prefetch_projection()
            cm.__enter__()
            self._cm = cm

    def release(self) -> None:
        cm, self._cm = self._cm, None
        if cm is not None:
            cm.__exit__(None, None, None)


@contextmanager
def projection_slot(
    *, user: bool = True, cancel_event: threading.Event | None = None
) -> Iterator[ProjectionSlot]:
    """Yield a :class:`ProjectionSlot`; release any acquired slot on exit."""
    slot = ProjectionSlot(user=user, cancel_event=cancel_event)
    try:
        yield slot
    finally:
        slot.release()


def user_projection_active() -> bool:
    """True while a user projection is running or waiting (for tests/telemetry)."""
    with _cond:
        return _user_active or _user_waiting > 0


@dataclass
class _Flight:
    future: Future[Any]
    cancel_event: threading.Event


class ProjectionFlights:
    """Coalesce identical in-flight projection fits and retire stale drafts.

    The projection route keeps blocking on its future (the response contract is
    unchanged), but two concurrent requests for the same view share one fit
    instead of queueing duplicate work. A streaming draft preview is disposable:
    when a full request for the same view arrives, its cancellation event is set
    (and its future cancelled if it has not started) so the draft handler can
    return immediately while the running fit aborts at its next progress checkpoint.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[Any, bool], _Flight] = {}

    def submit(
        self,
        base_key: Any,
        *,
        executor: Executor,
        compute: Callable[[threading.Event], Any],
        draft: bool = False,
    ) -> tuple[Future[Any], threading.Event]:
        key = (base_key, bool(draft))
        stale_draft: _Flight | None = None
        new_entry: _Flight | None = None
        with self._lock:
            if not draft:
                stale_draft = self._entries.pop((base_key, True), None)
                if stale_draft is not None:
                    stale_draft.cancel_event.set()
            entry = self._entries.get(key)
            if (
                entry is None
                or entry.future.done()
                or entry.cancel_event.is_set()
            ):
                cancel_event = threading.Event()
                future = executor.submit(compute, cancel_event)
                entry = _Flight(future=future, cancel_event=cancel_event)
                self._entries[key] = entry
                new_entry = entry
        if stale_draft is not None:
            stale_draft.future.cancel()
        if new_entry is not None:
            new_entry.future.add_done_callback(
                lambda f, k=key, e=new_entry: self._cleanup(k, e)
            )
        return entry.future, entry.cancel_event

    def _cleanup(self, key: tuple[Any, bool], entry: _Flight) -> None:
        with self._lock:
            if self._entries.get(key) is entry:
                self._entries.pop(key, None)
        # Mark the exception as retrieved so a cancelled or superseded draft
        # (whose caller already returned) does not log an unhandled future error.
        if not entry.future.cancelled():
            try:
                entry.future.exception()
            except Exception:
                pass
