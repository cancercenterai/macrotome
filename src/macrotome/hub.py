"""Released weights on Hugging Face: one repository per model, ``<namespace>/macrotome-<name>``."""

from __future__ import annotations

import os
from pathlib import Path

NAMESPACE = os.environ.get("MACROTOME_HF_NAMESPACE", "CancerCenterAI")
_MODEL = ("config.json", "model.safetensors")
FILES = {"segformer": _MODEL, "segformer-fast": _MODEL, "sam2": _MODEL, "sam3": ("lora.json", "lora.safetensors")}
REPOS = {"segformer": "macrotome-segformer", "segformer-fast": "macrotome-segformer-fast", "sam2": "macrotome-sam2.1",
         "sam3": "macrotome-sam3"}


def repo(model: str) -> str:
    """Hugging Face repository of ``model``."""
    return f"{NAMESPACE}/{REPOS[model]}"


def weights_path(model: str, revision: str | None = None) -> Path:
    """Local folder with a model's released files, downloaded from its repository on first use (Hugging Face
    cache)."""
    from huggingface_hub import snapshot_download

    if model not in FILES:
        raise ValueError(f"model must be one of {tuple(FILES)}")
    return Path(snapshot_download(repo(model), revision=revision, allow_patterns=list(FILES[model])))
