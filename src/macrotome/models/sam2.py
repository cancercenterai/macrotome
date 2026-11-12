"""SAM 2.1 Hiera-B+ fine-tuned for the three layers: a convolutional head on SAM 2's FPN features."""

from __future__ import annotations

from pathlib import Path

import numpy as np

BASE = "facebook/sam2.1-hiera-base-plus"
SIZE = 1024  # tile px at 8 µm/px
OVERLAP = 128
LAYERS = ("tissue", "pen", "quality")
N_TOK = 4
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _modules():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class LayerHead(nn.Module):
        """Tissue, pen and quality logits at stride 4 from SAM 2's three FPN levels (32, 64, 256 channels)."""

        def __init__(self, chans=(32, 64, 256), dim: int = 64):
            super().__init__()
            self.proj = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in chans)
            self.fuse = nn.Sequential(nn.Conv2d(3 * dim, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
                                      nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
                                      nn.Conv2d(128, len(LAYERS), 1))

        def forward(self, feats):
            size = feats[0].shape[-2:]
            x = [F.interpolate(p(f), size=size, mode="bilinear", align_corners=False) if i else p(f)
                 for i, (p, f) in enumerate(zip(self.proj, feats, strict=True))]
            return self.fuse(torch.cat(x, 1))

    class LayerPrompts(nn.Module):
        """Learned prompt tokens per layer for SAM 2's mask decoder (used for interactive refinement)."""

        def __init__(self, dim: int = 256):
            super().__init__()
            self.tokens = nn.Parameter(torch.zeros(len(LAYERS), N_TOK, dim))

    return LayerHead, LayerPrompts


def load(weights: Path | str, device: str):
    """SAM 2.1 from Hugging Face with the fine-tuned weights of ``weights`` (``{"model": state_dict}``)."""
    import torch
    from transformers import Sam2Model

    LayerHead, LayerPrompts = _modules()
    model = Sam2Model.from_pretrained(BASE)
    model.layer_head = LayerHead()
    model.layer_prompts = LayerPrompts()
    sd = torch.load(weights, map_location="cpu")["model"]
    missing, unexpected = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()},
                                                strict=False)
    if unexpected or any(not k.startswith("layer_prompts.") for k in missing):
        raise ValueError(f"{weights}: not a macrotome SAM 2.1 checkpoint ({(missing + unexpected)[:3]})")
    return model.to(device).eval()


def _embed(model, x):
    """Image embeddings as ``Sam2Model.get_image_embeddings``: three FPN levels of 32, 64 and 256 channels."""
    import torch

    x = x.float() / 255.0
    x = (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    b = x.shape[0]
    fm = list(model.get_image_features(x, return_dict=True).fpn_hidden_states)
    fm[-1] = fm[-1] + model.no_memory_embedding
    return [f.permute(1, 2, 0).view(b, -1, *s) for f, s in zip(fm, model.backbone_feature_sizes, strict=True)]


def _starts(n: int, tile: int, overlap: int) -> list[int]:
    if n <= tile:
        return [0]
    return sorted(set(list(range(0, n - tile, tile - overlap)) + [n - tile]))


def predict(model, image: np.ndarray, batch: int = 4) -> np.ndarray:
    """``(3, H, W)`` probabilities (tissue, pen, quality) of an RGB uint8 image at 8 µm/px, in 1024 px tiles."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    h, w = image.shape[:2]
    acc = np.zeros((3, h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    tiles = [(y0, x0) for y0 in _starts(h, SIZE, OVERLAP) for x0 in _starts(w, SIZE, OVERLAP)]
    with torch.inference_mode():
        for i in range(0, len(tiles), batch):
            part = tiles[i : i + batch]
            xs = []
            for y0, x0 in part:
                t = np.full((SIZE, SIZE, 3), 255, np.uint8)
                p = image[y0 : y0 + SIZE, x0 : x0 + SIZE]
                t[: p.shape[0], : p.shape[1]] = p
                xs.append(torch.from_numpy(t).permute(2, 0, 1))
            x = torch.stack(xs).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                sem = model.layer_head(_embed(model, x))
            probs = F.interpolate(sem.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False).sigmoid()
            for (y0, x0), pr in zip(part, probs.cpu().numpy(), strict=True):
                ph, pw = min(SIZE, h - y0), min(SIZE, w - x0)
                acc[:, y0 : y0 + ph, x0 : x0 + pw] += pr[:, :ph, :pw]
                cnt[y0 : y0 + ph, x0 : x0 + pw] += 1
    return acc / np.maximum(cnt, 1)
