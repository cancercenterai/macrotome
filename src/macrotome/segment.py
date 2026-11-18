"""Tissue, pen and quality layers of a whole-slide image with one of the released models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MPP = 8.0
TISSUE, PEN, QUALITY = 1, 2, 4  # bits of the label raster
LAYERS = {"tissue": TISSUE, "pen": PEN, "quality": QUALITY}
COLOURS = {"tissue": (0, 150, 210), "pen": (200, 0, 170), "quality": (245, 140, 0)}
MODELS = ("segformer", "segformer-fast", "sam2", "sam3")
SEGFORMERS = ("segformer", "segformer-fast")  # MiT-B2 and MiT-B0, same code
TIFF_SUFFIXES = (".tif", ".tiff")


@dataclass
class Result:
    """Layers of one slide at ``mpp`` and how they were made."""

    slide: str
    model: str
    mpp: float
    base_mpp: float
    labels: np.ndarray = field(repr=False)  # uint8 bits TISSUE | PEN | QUALITY
    probs: np.ndarray = field(repr=False)  # (3, H, W) float32: tissue, pen, quality
    seconds: dict[str, float] = field(default_factory=dict)
    image: np.ndarray | None = field(default=None, repr=False)  # the RGB input at ``mpp``

    def mask(self, layer: str) -> np.ndarray:
        """Boolean mask of ``tissue``, ``pen`` or ``quality``."""
        return (self.labels & LAYERS[layer]) > 0

    def summary(self) -> dict:
        """Area (mm²) and number of pieces per layer, sizes and timings."""
        px = (self.mpp / 1000) ** 2
        layers = {}
        for name in LAYERS:
            m = self.mask(name).astype(np.uint8)
            n = cv2.connectedComponents(m, connectivity=8)[0] - 1
            layers[name] = {"area_mm2": round(float(m.sum() * px), 3), "pieces": int(n)}
        d = {"slide": self.slide, "model": self.model, "mpp": self.mpp, "base_mpp": self.base_mpp,
             "seconds": self.seconds}
        return d | {"height": int(self.labels.shape[0]), "width": int(self.labels.shape[1]), "layers": layers}

    def geojson(self) -> dict:
        """Layers as a QuPath-compatible GeoJSON FeatureCollection in level-0 pixel coordinates."""
        return geojson(self)

    def write(self, out_dir: Path | str, probs: bool = False) -> dict[str, Path]:
        """Write the label TIFF, GeoJSON, JSON summary and overlay (see ``write``)."""
        return write(self, out_dir, probs)


def read_slide(path: Path | str, mpp: float = MPP, base_mpp: float | None = None) -> tuple[np.ndarray, float]:
    """RGB image of a whole slide at ``mpp`` µm/px and the slide's own (level 0) µm/px.

    TIFF files are read with tifffile (flat TIFFs larger than memory go through in strips), other formats (SVS, NDPI,
    MRXS, SCN, ...) with OpenSlide from the finest pyramid level that is not coarser than ``mpp``. Unscanned areas
    become white. ``base_mpp`` overrides the slide's own resolution when it is missing or wrong.
    """
    from macrotome.slide import _read_openslide, read_at_mpp

    path = Path(path)
    if path.suffix.lower() in TIFF_SUFFIXES:
        img, base, _ = read_at_mpp(path, mpp, base_mpp)
    else:
        img, base, _ = _read_openslide(path, mpp, base_mpp, reason=f"{path.suffix} is not read with tifffile")
    return img, base


def layers_from_probs(p: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Label bits from ``(3, H, W)`` probabilities: pen wins over tissue and quality."""
    pen = p[1] >= threshold
    out = np.where((p[0] >= threshold) & ~pen, TISSUE, 0).astype(np.uint8)
    out[pen] |= PEN
    out[(p[2] >= threshold) & ~pen] |= QUALITY
    return out


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Segmenter:
    """A loaded model. ``predict`` gives ``(3, H, W)`` probabilities for an RGB image at 8 µm/px, ``segment`` reads a
    slide and returns its layers.

    Parameters
    ----------
    model : str
        ``segformer``, ``segformer-fast`` (MiT-B0: 2.4x faster on the CPU, slightly less accurate), ``sam2`` or
        ``sam3``.
    weights : Path or str, optional
        Local folder with the model's files (``config.json`` and ``model.safetensors``; SAM 3: ``lora.json`` and
        ``lora.safetensors``); by default the released weights are downloaded from Hugging Face.
    device : str, optional
        ``cuda`` or ``cpu``; by default the GPU when there is one.
    tile : int, optional
        Tile side in px. SegFormer: default 2048 (512 px overlap), the setting of the published scores; a larger tile
        puts a whole slide through in one pass, which is barely faster, scores slightly worse and needs about 0.8 GB
        of GPU memory per megapixel. SAM 2.1 always uses 1024 px tiles, SAM 3 defaults to 2016 px.
    """

    def __init__(self, model: str = "segformer", weights: Path | str | None = None, device: str | None = None,
                 tile: int | None = None) -> None:
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if weights is None:
            from macrotome.hub import weights_path

            weights = weights_path(model)
        self.model, self.device = model, device or _default_device()
        if model in SEGFORMERS:
            from macrotome.models import segformer

            self.net, self.tile = segformer.load(weights, self.device), tile or segformer.TILE
        elif model == "sam2":
            from macrotome.models import sam2

            self.net, self.tile = sam2.load(weights, self.device), sam2.SIZE
        else:
            from macrotome.models import sam3

            self.tile = tile or sam3.TILE
            self.net, self.masks = sam3.load(weights, self.device, self.tile)

    def __repr__(self) -> str:
        return f"Segmenter({self.model!r}, device={self.device!r}, tile={self.tile})"

    def predict(self, image: np.ndarray) -> np.ndarray:
        """``(3, H, W)`` float32 probabilities (tissue, pen, quality) of an RGB uint8 image at 8 µm/px."""
        if self.model in SEGFORMERS:
            from macrotome.models import segformer

            p = segformer.predict(self.net, image, tile=self.tile)
        elif self.model == "sam2":
            from macrotome.models import sam2

            p = sam2.predict(self.net, image)
        else:
            from macrotome.models import sam3

            p = sam3.predict(self.net, self.masks, image, tile=self.tile)
        return p.astype(np.float32)

    __call__ = predict

    def segment(self, slide: Path | str, base_mpp: float | None = None, threshold: float = 0.5) -> Result:
        """Read ``slide`` at 8 µm/px and segment it."""
        return segment(slide, self, base_mpp, threshold)


def load(model: str = "segformer", weights: Path | str | None = None, device: str | None = None,
         tile: int | None = None) -> Segmenter:
    """Load a released model: ``macrotome.load("segformer")``, ``"segformer-fast"``, ``"sam2"`` or ``"sam3"`` (see
    ``Segmenter``)."""
    return Segmenter(model, weights, device, tile)


def segment(slide: Path | str, model: Segmenter | str = "segformer", base_mpp: float | None = None,
            threshold: float = 0.5) -> Result:
    """Layers of one slide. ``model`` is a loaded ``Segmenter`` or a model name (loaded for this call)."""
    seg = model if isinstance(model, Segmenter) else load(model)
    t0 = time.perf_counter()
    img, base = read_slide(slide, MPP, base_mpp)
    t1 = time.perf_counter()
    probs = seg.predict(img)
    t2 = time.perf_counter()
    return Result(Path(slide).name, seg.model, MPP, base, layers_from_probs(probs, threshold), probs,
                  {"read": round(t1 - t0, 2), "model": round(t2 - t1, 2)}, img)


def polygons(mask: np.ndarray, scale: float, min_px: int = 4) -> list[list[list[list[float]]]]:
    """Polygons (exterior first, then holes) of a binary mask, coordinates multiplied by ``scale``.

    Contours run through the centres of the boundary pixels (half a pixel, 4 µm, inside the mask's edge); ``scale``
    maps those centres onto the slide's level 0.
    """
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or cv2.contourArea(c) < min_px:
            continue
        rings = [c]
        j = hier[i][2]
        while j != -1:
            if cv2.contourArea(cnts[j]) >= min_px:
                rings.append(cnts[j])
            j = hier[j][0]
        poly = []
        for r in rings:
            pts = ((r[:, 0, :].astype(np.float64) + 0.5) * scale).round(1).tolist()
            if len(pts) < 3:
                continue
            poly.append(pts + [pts[0]])
        if poly:
            out.append(poly)
    return out


def valid_multipolygon(polys: list[list[list[list[float]]]]):
    """Valid shapely MultiPolygon of ``polygons`` output: traced contours can touch themselves, ``buffer(0)`` and a
    union repair that; parts that are not polygons are dropped."""
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union

    g = unary_union([Polygon(p[0], p[1:]).buffer(0) for p in polys])
    parts = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
    return MultiPolygon(parts)


def geojson(res: Result) -> dict:
    """Layers as a GeoJSON FeatureCollection in level-0 pixel coordinates (QuPath's import format: one feature per
    layer, a valid MultiPolygon with a ``classification``)."""
    from shapely.geometry import mapping

    scale = res.mpp / res.base_mpp
    feats = []
    for name in LAYERS:
        polys = polygons(res.mask(name), scale)
        if not polys:
            continue
        geom = mapping(valid_multipolygon(polys))
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"objectType": "annotation",
                                     "classification": {"name": name, "color": list(COLOURS[name])}}})
    return {"type": "FeatureCollection", "features": feats}


def overlay(image: np.ndarray, labels: np.ndarray, max_side: int = 2048) -> np.ndarray:
    """RGB preview: each layer painted on the image (quality, then tissue, then pen on top)."""
    out = image.astype(np.float32)
    for name in ("quality", "tissue", "pen"):
        m = (labels & LAYERS[name]) > 0
        out[m] = out[m] * 0.45 + np.array(COLOURS[name], np.float32) * 0.55
    out = out.astype(np.uint8)
    f = max_side / max(out.shape[:2])
    if f < 1:
        out = cv2.resize(out, (round(out.shape[1] * f), round(out.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return out


def write(res: Result, out_dir: Path | str, probs: bool = False) -> dict[str, Path]:
    """Write ``<stem>.layers.tif`` (label bits, with resolution tags), ``<stem>.geojson``, ``<stem>.json`` and
    ``<stem>.overlay.jpg``; with ``probs``, also ``<stem>.probs.tif`` (uint8 probabilities, 3 channels)."""
    import tifffile

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(res.slide).stem
    files = {"layers": out / f"{stem}.layers.tif", "geojson": out / f"{stem}.geojson",
             "summary": out / f"{stem}.json", "overlay": out / f"{stem}.overlay.jpg"}
    res_cm = 1e4 / res.mpp
    tifffile.imwrite(files["layers"], res.labels, tile=(256, 256), compression="zlib", photometric="minisblack",
                     resolution=(res_cm, res_cm), resolutionunit="CENTIMETER")
    files["geojson"].write_text(json.dumps(geojson(res)))
    files["summary"].write_text(json.dumps(res.summary(), indent=2))
    if res.image is not None:
        cv2.imwrite(str(files["overlay"]), cv2.cvtColor(overlay(res.image, res.labels), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        del files["overlay"]
    if probs:
        files["probs"] = out / f"{stem}.probs.tif"
        u8 = np.rint(np.moveaxis(res.probs, 0, -1) * 255).astype(np.uint8)
        tifffile.imwrite(files["probs"], u8, compression="zlib", photometric="rgb")
    return files
