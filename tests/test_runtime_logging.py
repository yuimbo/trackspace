"""Third-party log/warning noise is filtered without hiding project logs."""

from __future__ import annotations

import logging
import os
import warnings

from backend.runtime_logging import configure_runtime_logging


def test_configure_runtime_logging_quiets_known_noise(monkeypatch):
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    configure_runtime_logging()

    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    import transformers.utils.logging as tf_logging

    assert tf_logging.is_progress_bar_enabled() is False
    assert logging.getLogger("httpx").level == logging.WARNING
    # openTSNE's INFO lines are fixed at source, not hidden at logger level.
    assert logging.getLogger("openTSNE").level == logging.NOTSET
    assert logging.getLogger("backend.embeddings.layout").level == logging.NOTSET

    with warnings.catch_warnings(record=True) as caught:
        warnings.warn(
            "An output with one or more elements was resized since it had shape []",
            UserWarning,
        )
    assert caught == []
