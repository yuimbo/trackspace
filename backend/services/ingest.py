"""Durable ``ingest`` job handler: lossless → MP3 conversion on the queue.

The handler receives a batch of jobs with ``{"path": <virtual>, "library":
<library id>}``. Lossless files are transcoded to a sibling MP3, the source is
removed, and the optional ``on_ingested`` callback enqueues analysis for the
new MP3. MP3 and kept lossy files are successful no-ops.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

from backend.jobs.worker import Job, JobResult
from backend.services import audio_formats
from backend.services.library_context import current_library_id, library_context
from backend.services.transcode import (
    ffmpeg_available,
    is_lossless_container,
    probe_audio,
    transcode_to_mp3,
)

log = logging.getLogger(__name__)


def make_ingest_handler(
    deps: Any,
    *,
    on_ingested: Callable[[str, str], None] | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Build a :data:`~backend.jobs.worker.JobHandler` over *deps*."""

    def _handle(job: Job) -> JobResult:
        payload = job.payload or {}
        relpath = payload.get("path")
        if not isinstance(relpath, str) or not relpath.strip():
            return JobResult.failure("Missing path in ingest job", retry=False)
        library_id = payload.get("library") or current_library_id()

        try:
            with library_context(library_id):
                abs_path = deps.resolve_virtual_path(relpath)
        except Exception:
            return JobResult.failure("Could not resolve file path", retry=False)

        if not os.path.isfile(abs_path):
            return JobResult.failure("File not found", retry=False)
        if not audio_formats.is_audio(abs_path):
            return JobResult.failure("Unsupported audio format", retry=False)

        try:
            lossless = is_lossless_container(abs_path)
        except Exception:
            log.exception("ingest: classification failed for job %s", job.id)
            return JobResult.failure("Could not classify audio file", retry=False)

        if not lossless:
            # MP3 / kept lossy formats need no conversion; still notify the app
            # so analysis is queued for this newly uploaded track.
            if on_ingested is not None:
                try:
                    on_ingested(str(library_id), relpath)
                except Exception:
                    log.exception("ingest: on_ingested callback failed for job %s", job.id)
            return JobResult.success()

        dest = audio_formats.replace_with_mp3(abs_path)
        if dest == abs_path:
            return JobResult.success()

        try:
            with library_context(library_id):
                dest_vpath = deps.virtual_from_abs(dest)
        except Exception:
            return JobResult.failure("Could not resolve destination path", retry=False)

        existing_ok = False
        if os.path.isfile(dest):
            info = probe_audio(dest)
            existing_ok = bool(
                info
                and info.get("codec_name") == "mp3"
                and info.get("duration", 0) > 0
            )

        if not existing_ok:
            if not ffmpeg_available():
                return JobResult.failure(
                    "Transcoding unavailable: ffmpeg is not installed",
                    retry=False,
                )
            try:
                transcode_to_mp3(abs_path, dest)
            except Exception as exc:
                msg = str(exc) if isinstance(exc, RuntimeError) else "Transcode failed"
                log.warning("ingest: transcode job %s failed: %s", job.id, msg)
                return JobResult.failure(msg or "Transcode failed", retry=True)

        try:
            os.remove(abs_path)
        except FileNotFoundError:
            pass
        except OSError:
            return JobResult.failure("Could not remove lossless source", retry=True)

        if on_ingested is not None:
            try:
                on_ingested(str(library_id), dest_vpath)
            except Exception:
                log.exception("ingest: on_ingested callback failed for job %s", job.id)

        return JobResult.success(converted=dest_vpath)

    def _handler(jobs: Sequence[Job]) -> dict[int, JobResult]:
        results: dict[int, JobResult] = {}
        for job in jobs:
            try:
                results[job.id] = _handle(job)
            except Exception:
                log.exception("ingest: unexpected error for job %s", job.id)
                results[job.id] = JobResult.failure("Ingest failed", retry=True)
        return results

    return _handler
