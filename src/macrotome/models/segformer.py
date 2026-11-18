"""SegFormer (MiT-B2, or MiT-B0 for ``segformer-fast``) with sigmoid heads for tissue, pen and quality: transformers'
``SegformerForSemanticSegmentation``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

LAYERS = ("tissue", "pen", "quality")
TILE = 2048
OVERLAP = 512
MARGIN = 32
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load(weights: Path | str, device: str):
    """The network of a released SegFormer: a folder with ``config.json`` and ``model.safetensors``."""
    import torch
    from transformers import SegformerForSemanticSegmentation

    net = SegformerForSemanticSegmentation.from_pretrained(weights, dtype=torch.float32, attn_implementation="sdpa")
    if tuple(net.config.id2label.get(i) for i in range(net.config.num_labels)) != LAYERS:
        raise ValueError(f"{weights}: not a SegFormer with {', '.join(LAYERS)} heads")
    # transformers builds these norms with eps 1e-5 whatever the config says; MiT, as trained, uses 1e-6
    for stage in net.segformer.stages:
        stage.layer_norm.eps = net.config.layer_norm_eps
        for block in stage.blocks:
            block.layernorm_before.eps = block.layernorm_after.eps = net.config.layer_norm_eps
    return net.to(device).eval()


def _ramp(n: int, overlap: int, start: bool, end: bool) -> np.ndarray:
    """1-D blending weight of a tile: rises over ``overlap`` pixels on sides that have a neighbour."""
    w = np.ones(n, np.float32)
    k = min(overlap, n // 2)
    r = (np.arange(k, dtype=np.float32) + 0.5) / k
    if start:
        w[:k] = r
    if end:
        w[n - k :] = r[::-1]
    return w


def predict(net, image: np.ndarray, tile: int = TILE, overlap: int = OVERLAP) -> np.ndarray:
    """``(3, H, W)`` probabilities (tissue, pen, quality) of an RGB uint8 image at 8 µm/px.

    Images of at most ``tile**2`` pixels go through in one pass; larger ones in overlapping tiles blended with linear
    weights across the overlap. Each side of a tile that is an edge of the image gets ``MARGIN`` px of white (glass),
    then white up to a multiple of 32: zero padding inside the network (grey after normalisation) at the image edge
    made glass next to it look like tissue.
    """
    import torch
    import torch.nn.functional as F

    device = next(net.parameters()).device
    h, w = image.shape[:2]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def run(img: np.ndarray, top: bool, left: bool, bottom: bool, right: bool) -> np.ndarray:
        pt, pl, pb, pr = (MARGIN * e for e in (top, left, bottom, right))
        pb += -(img.shape[0] + pt + pb) % 32
        pr += -(img.shape[1] + pl + pr) % 32
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].to(device)
        x = (F.pad(x.float(), (pl, pr, pt, pb), value=255.0) / 255.0 - mean) / std
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = F.interpolate(net(pixel_values=x).logits, scale_factor=4, mode="bilinear", align_corners=True)
            p = torch.sigmoid(logits.float())
        return p[0, :, pt : pt + img.shape[0], pl : pl + img.shape[1]].cpu().numpy()

    if h * w <= tile * tile:
        return run(image, True, True, True, True)

    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        return sorted(set(list(range(0, n - tile, tile - overlap)) + [n - tile]))

    out, total = None, np.zeros((h, w), np.float32)
    for y0 in starts(h):
        for x0 in starts(w):
            p = run(image[y0 : y0 + tile, x0 : x0 + tile], y0 == 0, x0 == 0, y0 + tile >= h, x0 + tile >= w)
            if out is None:
                out = np.zeros((p.shape[0], h, w), np.float32)
            th, tw = p.shape[1:]
            wt = np.outer(_ramp(th, overlap, y0 > 0, y0 + th < h), _ramp(tw, overlap, x0 > 0, x0 + tw < w))
            out[:, y0 : y0 + th, x0 : x0 + tw] += p * wt
            total[y0 : y0 + th, x0 : x0 + tw] += wt
    return out / np.maximum(total, 1e-6)
