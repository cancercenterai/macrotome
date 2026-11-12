"""SAM 3 with LoRA adapters and one learned prompt per layer (tissue, pen, quality).

The base model (``facebook/sam3``) is gated on Hugging Face and comes under Meta's SAM License; the adapter file
holds only the LoRA weights and the learned prompts.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BASE = "facebook/sam3"
PROMPTS = {"tissue": "tissue", "pen": "pen marker", "quality": "image artifact"}
SIZE = 1008  # SAM 3's input size
TILE = 2016  # default tile px at 8 µm/px (the ViT's global attention extended by ``set_input_size``)
OVERLAP = 128
ADAPTED = ("vision_encoder", "detr_encoder", "detr_decoder", "mask_decoder", "dot_product_scoring")
RANK, ALPHA = 16, 32


def _lora_class():
    from torch import nn

    class LoRA(nn.Module):
        """``base(x) + B(A(x)) · alpha / r``."""

        def __init__(self, base: nn.Module):
            super().__init__()
            self.base, self.enabled = base, True
            if isinstance(base, nn.Linear):
                self.a = nn.Linear(base.in_features, RANK, bias=False)
                self.b = nn.Linear(RANK, base.out_features, bias=False)
            else:
                self.a = nn.Conv2d(base.in_channels, RANK, base.kernel_size, base.stride, base.padding, base.dilation,
                                   bias=False)
                self.b = nn.Conv2d(RANK, base.out_channels, 1, bias=False)
            nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.b.weight)
            self.scale = ALPHA / RANK

        def __getattr__(self, name: str):
            # SAM 3 reads attributes of its layers (``projection.weight.dtype``): answer for the wrapped layer
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(super().__getattr__("base"), name)

        def forward(self, x):
            y = self.base(x)
            if self.enabled:
                y = y + self.b(self.a(x.to(self.a.weight.dtype))).to(y.dtype) * self.scale
            return y

    return LoRA


def set_input_size(model, size: int) -> None:
    """Let the ViT's global-attention layers take ``size`` px inputs (SAM 3 fixes their RoPE grid at 1008 px).

    Positions keep SAM 3's spacing per token, so a larger input extends their range instead of compressing them.
    """
    import torch
    from transformers.models.sam3.modeling_sam3 import Sam3ViTLayer

    n = size // 14
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    for m in model.vision_encoder.modules():
        if isinstance(m, Sam3ViTLayer) and m.window_size == 0:
            spacing = m.config.window_size / (m.config.image_size // m.config.patch_size)
            pos = torch.stack([xx.flatten(), yy.flatten()], -1) * spacing
            m.position_ids = pos.to(m.position_ids.device, m.position_ids.dtype)


def load(weights: Path | str, device: str, tile: int = TILE):
    """SAM 3 with the adapters and layer prompts of ``weights`` (``{"lora": state_dict}``); returns
    ``(model, attention masks of the layer prompts)``."""
    import torch
    from torch import nn
    from transformers import Sam3Model, Sam3Processor

    LoRA = _lora_class()
    proc = Sam3Processor.from_pretrained(BASE)
    model = Sam3Model.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    for top in ADAPTED:
        for mod in list(getattr(model, top).modules()):
            for cname, child in list(mod.named_children()):
                ok = isinstance(child, nn.Linear) or (isinstance(child, nn.Conv2d) and child.groups == 1)
                if ok and not isinstance(mod, LoRA):
                    setattr(mod, cname, LoRA(child))
    model.to(device)
    for m in model.modules():
        if isinstance(m, LoRA):
            m.a.float()
            m.b.float()
    masks, start = {}, {}
    with torch.no_grad():
        for layer, prompt in PROMPTS.items():
            t = proc(text=prompt, return_tensors="pt")
            ids, mask = t["input_ids"].to(device), t["attention_mask"].to(device)
            start[layer] = model.get_text_features(input_ids=ids, attention_mask=mask).pooler_output
            masks[layer] = mask
    model.layer_prompts = nn.ParameterDict({k: nn.Parameter(e.detach().float().clone()) for k, e in start.items()})
    sd = torch.load(weights, map_location="cpu")["lora"]
    got = model.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=False)
    if got.unexpected_keys:
        raise ValueError(f"{weights}: not a macrotome SAM 3 adapter file ({got.unexpected_keys[:3]})")
    model.eval()
    if tile != SIZE:
        set_input_size(model, tile)
    return model, masks


def _starts(n: int, tile: int, overlap: int) -> list[int]:
    if n <= tile:
        return [0]
    return sorted(set(list(range(0, n - tile, tile - overlap)) + [n - tile]))


def predict(model, masks: dict, image: np.ndarray, tile: int = TILE, batch: int | None = None) -> np.ndarray:
    """``(3, H, W)`` probabilities (tissue, pen, quality) of an RGB uint8 image at 8 µm/px: the semantic head of each
    learned layer prompt, in ``tile`` px tiles (the size ``load`` set)."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    batch = batch or (4 if tile <= SIZE else 1)
    h, w = image.shape[:2]
    acc = np.zeros((3, h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    tiles = [(y0, x0) for y0 in _starts(h, tile, OVERLAP) for x0 in _starts(w, tile, OVERLAP)]
    dtype = next(model.parameters()).dtype
    with torch.inference_mode():
        for i in range(0, len(tiles), batch):
            part = tiles[i : i + batch]
            xs = []
            for y0, x0 in part:
                t = np.full((tile, tile, 3), 255, np.uint8)
                p = image[y0 : y0 + tile, x0 : x0 + tile]
                t[: p.shape[0], : p.shape[1]] = p
                xs.append(torch.from_numpy(t).permute(2, 0, 1))
            x = (torch.stack(xs).to(device).float() / 255.0 - 0.5) / 0.5
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                vis = model.get_vision_features(pixel_values=x.to(dtype))
                sem = []
                for layer in PROMPTS:
                    emb = model.layer_prompts[layer].to(model.text_projection.weight.dtype)
                    te = SimpleNamespace(pooler_output=emb.expand(len(part), -1, -1))
                    o = model(vision_embeds=vis, text_embeds=te, attention_mask=masks[layer].expand(len(part), -1))
                    sem.append(o.semantic_seg.float()[:, 0].sigmoid())
            maps = torch.stack(sem, 1)
            probs = F.interpolate(maps, size=(tile, tile), mode="bilinear", align_corners=False).cpu().numpy()
            for (y0, x0), pr in zip(part, probs, strict=True):
                ph, pw = min(tile, h - y0), min(tile, w - x0)
                acc[:, y0 : y0 + ph, x0 : x0 + pw] += pr[:, :ph, :pw]
                cnt[y0 : y0 + ph, x0 : x0 + pw] += 1
    return acc / np.maximum(cnt, 1)
