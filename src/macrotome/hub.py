"""Released weights on Hugging Face."""

from __future__ import annotations

import os
from pathlib import Path

REPO = os.environ.get("MACROTOME_HF_REPO", "cancercenterai/macrotome")
FILES = {"segformer": "segformer.pt", "sam2": "sam2_layers.pt", "sam3": "sam3_lora.pt"}


def weights_path(model: str, revision: str | None = None) -> Path:
    """Local path of a model's released weights, downloaded from ``REPO`` on first use (Hugging Face cache)."""
    from huggingface_hub import hf_hub_download

    if model not in FILES:
        raise ValueError(f"model must be one of {tuple(FILES)}")
    return Path(hf_hub_download(REPO, FILES[model], revision=revision))
