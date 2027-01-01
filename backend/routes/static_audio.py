from __future__ import annotations

import os
import re
from collections.abc import Callable

from flask import Blueprint, abort, request, send_file, send_from_directory

#: Audio extensions the preview endpoint may serve, mapped to their MIME type.
AUDIO_MIME_TYPES = {
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".wave": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".wma": "audio/x-ms-wma",
    ".alac": "audio/x-alac",
}


def audio_mime_type(path: str) -> str | None:
    """Return the MIME type for an allowed audio path, or None if not audio."""
    return AUDIO_MIME_TYPES.get(os.path.splitext(path)[1].lower())


#: Maximum bytes served for an open-ended ``Range: bytes=N-`` request. Buffering
#: proxies (e.g. Cloudflare Quick Tunnels) hold a whole GET/206 response until it
#: ends, so an uncapped open-ended range on a 50 MB mix stalls playback for the
#: entire download. Capping lets the preview's range reader (mediabunny UrlSource
#: and native <audio>) receive each chunk promptly and request the next one.
MAX_OPEN_RANGE_BYTES = 1 << 20

_OPEN_RANGE_RE = re.compile(r"^\s*bytes=(\d+)-\s*$")


def _cap_open_range(range_header: str | None) -> str | None:
    """Turn an open-ended ``bytes=start-`` range into a bounded chunk, if open."""
    if not range_header:
        return None
    match = _OPEN_RANGE_RE.match(range_header)
    if not match:
        return None
    start = int(match.group(1))
    return f"bytes={start}-{start + MAX_OPEN_RANGE_BYTES - 1}"


def create_static_audio_blueprint(
    *,
    dist_dir: str,
    resolve_virtual_path: Callable[[str], str],
) -> Blueprint:
    bp = Blueprint("static_audio", __name__)

    @bp.route("/")
    def index():
        if os.path.isdir(dist_dir):
            return send_from_directory(dist_dir, "index.html")
        return (
            "Frontend not built. Run <code>npm run build</code> in <code>frontend/</code>, "
            "or use the Vite dev server (<code>npm run dev</code>) for development."
        ), 404

    @bp.route("/assets/<path:filename>")
    def serve_assets(filename: str):
        response = send_from_directory(os.path.join(dist_dir, "assets"), filename)
        # Vite emits content-hashed filenames; cache them immutably.
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    @bp.route("/api/audio/<path:relpath>")
    def api_audio(relpath: str):
        """Stream an mp3 file for hover-preview playback."""
        abs_path = resolve_virtual_path(relpath)
        mimetype = audio_mime_type(abs_path)
        if mimetype is None or not os.path.isfile(abs_path):
            abort(404)
        capped = _cap_open_range(request.headers.get("Range"))
        if capped:
            # send_file's make_conditional reads HTTP_RANGE from the environ.
            request.environ["HTTP_RANGE"] = capped
        response = send_file(abs_path, mimetype=mimetype)
        # Hover preloading warms this URL in a detached element; let the shared
        # playback element reuse the cached bytes instead of re-downloading.
        response.headers["Cache-Control"] = "private, max-age=3600"
        return response

    return bp
