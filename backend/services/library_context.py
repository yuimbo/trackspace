"""Request/job-scoped library selection.

Trackspace was single-library: every root in ``state.roots`` belonged to one
owner. With user libraries, every library-scoped operation (folder tree, track
list, projection, clustering, supervised head, ...) must know *which* library
the request or job is about.

The choice rides on a :class:`contextvars.ContextVar` so the existing closures
and helpers keep their signatures: ``current_library_id()`` is the selected
library, defaulting to the legacy admin library. HTTP routes resolve the id
once per request (``services.access.bind_request_library``) and background
handlers set it from the job payload (:func:`library_context`); the shared
thread pool copies the caller's context automatically.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

#: The admin's pre-existing library (roots from ``data/roots.json``).
LEGACY_LIBRARY_ID = "legacy"

_current_library: ContextVar[str] = ContextVar(
    "trackspace_library_id", default=LEGACY_LIBRARY_ID
)


def current_library_id() -> str:
    """Library id for the current request/job (legacy admin library by default)."""
    return _current_library.get() or LEGACY_LIBRARY_ID


def set_current_library_id(library_id: str | None) -> None:
    """Set the library for the current context (``None`` resets to legacy)."""
    _current_library.set(library_id or LEGACY_LIBRARY_ID)


@contextmanager
def library_context(library_id: str | None) -> Iterator[None]:
    """Temporarily run a block in the context of *library_id*."""
    token = _current_library.set(library_id or LEGACY_LIBRARY_ID)
    try:
        yield
    finally:
        _current_library.reset(token)
