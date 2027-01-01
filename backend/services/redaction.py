"""Redact local filesystem paths from client-facing messages on the user port."""

from __future__ import annotations

import re
from typing import Any

#: An absolute POSIX path split into one or more ``/segment`` runs. The negative
#: lookbehind keeps URL paths and relative paths untouched while still matching
#: paths wrapped in quotes, parentheses or after a space.
_ABS_POSIX_PATH_RE = re.compile(r"(?<![\w.:/])(?:/[^\s/'\"()<>\[\],;:]+)+")


def redact_local_paths(text: str) -> str:
    """Replace absolute local POSIX paths in *text* with ``<path>``."""
    return _ABS_POSIX_PATH_RE.sub("<path>", text)


def redact_error(value: Any) -> Any:
    """Redact a server error value, coercing non-strings safely."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    return redact_local_paths(value)
