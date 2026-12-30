"""Quiet noisy third-party runtime logs and warnings.

Call :func:`configure_runtime_logging` once per process entry point (the server
and the spawned features-worker children). It only touches third-party noise we
do not control:

* ``httpx`` logs every Hugging Face request at INFO (including the benign
  ``processor_config.json`` probe that MERT's feature extractor resolves by
  falling back to ``preprocessor_config.json``).
* transformers/huggingface_hub render tqdm progress bars (``Loading weights: …``)
  and transformers spawns a background ``.bin -> safetensors`` conversion probe
  that makes Hub API calls even when loading a cached bin-only checkpoint.
* PyTorch's MPS ``torch.stft`` emits a benign resize deprecation warning from its
  internals for MERT's mel frontend (output values match CPU within 5e-7).

Root causes that were fixable live at their source instead: openTSNE's per-fit
INFO lines are gone via explicit arguments in ``projection_backends._fit_tsne``,
and madmom's NumPy 2.4 dtype deprecation is handled around its model load in
``madmom_tempo._get_processors``.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings


def configure_runtime_logging() -> None:
    """Reduce third-party log/warning spam without hiding project logs."""
    # Set before any model load: transformers reads these at from_pretrained time.
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # transformers may already be imported (app.py imports clap eagerly), in which
    # case its tqdm flag was latched at import time; flip it via the public API
    # without forcing a transformers import in light entry points.
    tf_logging = sys.modules.get("transformers.utils.logging")
    if tf_logging is not None:
        tf_logging.disable_progress_bar()
    # PyTorch's MPS STFT reuses an ``out=`` tensor and warns while resizing it;
    # it is internal, metadata-only, and benign (CPU parity verified).
    warnings.filterwarnings(
        "ignore",
        message=r"An output with one or more elements was resized.*",
        category=UserWarning,
    )
