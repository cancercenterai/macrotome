"""Released weights on Hugging Face: one repository per model, ``<namespace>/macrotome-<name>``."""

from __future__ import annotations

import os
from pathlib import Path

NAMESPACE = os.environ.get("MACROTOME_HF_NAMESPACE", "CancerCenterAI")
FILES = {"segformer": "segformer.pt", "segformer-fast": "segformer_b0.pt", "sam2": "sam2_layers.pt",
         "sam3": "sam3_lora.pt"}
REPOS = {"segformer": "macrotome-segformer", "segformer-fast": "macrotome-segformer-fast", "sam2": "macrotome-sam2.1",
         "sam3": "macrotome-sam3"}


def repo(model: str) -> str:
    """Hugging Face repository of ``model``."""
    return f"{NAMESPACE}/{REPOS[model]}"


def weights_path(model: str, revision: str | None = None) -> Path:
    """Local path of a model's released weights, downloaded from its repository on first use (Hugging Face cache)."""
    from huggingface_hub import hf_hub_download

    if model not in FILES:
        raise ValueError(f"model must be one of {tuple(FILES)}")
    return Path(hf_hub_download(repo(model), FILES[model], revision=revision))
