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
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_cond = threading.Condition()
#: Requests waiting to run (user only; a prefetch waits without counting as a request).
_user_waiting = 0
_user_active = False
_prefetch_active = False


@contextmanager
def user_projection() -> Iterator[None]:
    """Hold the projection slot for a user-requested fit."""
    global _user_waiting, _user_active
    with _cond:
        _user_waiting += 1
        while _user_active or _prefetch_active:
            _cond.wait()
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

    def __init__(self, *, user: bool = True) -> None:
        self._user = user
        self._cm: Any = None

    def acquire(self) -> None:
        if self._cm is None:
            cm = user_projection() if self._user else prefetch_projection()
            cm.__enter__()
            self._cm = cm

    def release(self) -> None:
        cm, self._cm = self._cm, None
        if cm is not None:
            cm.__exit__(None, None, None)


@contextmanager
def projection_slot(*, user: bool = True) -> Iterator[ProjectionSlot]:
    """Yield a :class:`ProjectionSlot`; release any acquired slot on exit."""
    slot = ProjectionSlot(user=user)
    try:
        yield slot
    finally:
        slot.release()


def user_projection_active() -> bool:
    """True while a user projection is running or waiting (for tests/telemetry)."""
    with _cond:
        return _user_active or _user_waiting > 0
