"""Reading whole-slide images at a target resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile
import zarr

_UNIT_TO_UM = {2: 25_400.0, 3: 10_000.0}  # TIFF ResolutionUnit: inch, centimetre
_STRIP_ROWS = 512
_WHOLE_LEVEL_PX = 1 << 28  # levels up to this many pixels (0.8 GB as RGB) are resampled in one call, larger in strips


@dataclass(frozen=True)
class Level:
    """One pyramid level of a slide."""

    index: int
    height: int
    width: int
    mpp: float


def tiff_mpp(page: tifffile.TiffPage) -> float | None:
    """Microns per pixel from the TIFF resolution tags, or ``None`` if absent."""
    res, unit = page.tags.get("XResolution"), page.tags.get("ResolutionUnit")
    if res is None or unit is None or unit.value not in _UNIT_TO_UM:
        return None
    num, den = res.value
    if num == 0 or den == 0:
        return None
    mpp = _UNIT_TO_UM[unit.value] * den / num
    # Writers without a calibration emit 1 px/unit or similar placeholders.
    return mpp if 0.05 < mpp < 50 else None


def levels(tif: tifffile.TiffFile, base_mpp: float) -> list[Level]:
    """Pyramid levels of series 0 with their physical resolution."""
    s = tif.series[0]
    h0, w0 = s.levels[0].shape[:2]
    return [Level(i, *lv.shape[:2], base_mpp * w0 / lv.shape[1]) for i, lv in enumerate(s.levels)]


def read_at_mpp(path: Path | str, target_mpp: float, base_mpp: float | None = None) -> tuple[np.ndarray, float, float]:
    """Read a whole slide resampled to ``target_mpp``.

    Reads the coarsest pyramid level that is still at least as fine as the
    target and resamples it: area averaging when shrinking, bilinear when the
    slide is coarser than the target. Levels too large for one call go through
    in horizontal strips, so slides without a pyramid do not need to fit in
    memory at full resolution.

    Parameters
    ----------
    path : Path or str
        Pyramidal (or flat) TIFF.
    target_mpp : float
        Output microns per pixel.
    base_mpp : float, optional
        Level-0 resolution; read from the TIFF tags when omitted.

    Returns
    -------
    image : np.ndarray
        ``(H, W, 3)`` uint8 RGB.
    base_mpp : float
        Level-0 resolution used.
    scale : float
        Output pixels per level-0 pixel.
    """
    try:
        return _read_tifffile(path, target_mpp, base_mpp)
    except (RuntimeError, tifffile.TiffFileError) as e:
        # Some TIFFs have IFDs tifffile cannot parse (e.g. "incompatible keyframe")
        # that OpenSlide reads fine.
        return _read_openslide(path, target_mpp, base_mpp, reason=str(e))


def _read_openslide(path: Path | str, target_mpp: float, base_mpp: float | None, reason: str):
    import openslide

    slide = openslide.OpenSlide(str(path))
    if base_mpp is None:
        mpp = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
        if mpp is None:
            raise ValueError(f"{path}: tifffile failed ({reason}) and OpenSlide has no mpp; pass base_mpp")
        base_mpp = float(mpp)
    w0, h0 = slide.dimensions
    out_w, out_h = max(1, round(w0 * base_mpp / target_mpp)), max(1, round(h0 * base_mpp / target_mpp))
    downs = [d for d in slide.level_downsamples if base_mpp * d <= target_mpp * 1.001]
    level = slide.level_downsamples.index(max(downs)) if downs else 0
    lw, lh = slide.level_dimensions[level]
    ds = slide.level_downsamples[level]
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    fy = lh / out_h
    for r0 in range(0, out_h, _STRIP_ROWS):
        r1 = min(r0 + _STRIP_ROWS, out_h)
        s0, s1 = math.floor(r0 * fy), min(math.ceil(r1 * fy), lh)
        region = slide.read_region((0, round(s0 * ds)), level, (lw, s1 - s0))
        rgba = np.asarray(region)
        # Transparent (unscanned) pixels become white, like glass.
        rgb = np.where(rgba[..., 3:4] == 0, 255, rgba[..., :3]).astype(np.uint8)
        out[r0:r1] = cv2.resize(rgb, (out_w, r1 - r0), interpolation=cv2.INTER_AREA if out_w < lw else cv2.INTER_LINEAR)
    slide.close()
    return out, base_mpp, out_w / w0


def _read_tifffile(path: Path | str, target_mpp: float, base_mpp: float | None):
    with tifffile.TiffFile(path) as tif:
        if base_mpp is None:
            base_mpp = tiff_mpp(tif.pages[0])
        if base_mpp is None:
            raise ValueError(f"{path}: no resolution in TIFF tags; pass base_mpp")
        lv = levels(tif, base_mpp)
        src = max((x for x in lv if x.mpp <= target_mpp * 1.001), key=lambda x: x.mpp, default=lv[0])
        h0, w0 = lv[0].height, lv[0].width
        out_h = max(1, round(h0 * base_mpp / target_mpp))
        out_w = max(1, round(w0 * base_mpp / target_mpp))
        # ``levels[0].aszarr()`` of a pyramid is a group of all levels, not an array: ask for the level by index
        store = tif.series[0].aszarr(level=src.index)
        arr = zarr.open(store, mode="r")
        # enlarging (a slide coarser than the target): bilinear, as the models were trained and evaluated
        interp = cv2.INTER_AREA if out_w < src.width else cv2.INTER_LINEAR
        if src.height * src.width <= _WHOLE_LEVEL_PX:
            out = cv2.resize(np.asarray(arr[:])[..., :3], (out_w, out_h), interpolation=interp)
        else:
            out = np.empty((out_h, out_w, 3), dtype=np.uint8)
            fy = src.height / out_h
            for r0 in range(0, out_h, _STRIP_ROWS):
                r1 = min(r0 + _STRIP_ROWS, out_h)
                s0, s1 = math.floor(r0 * fy), min(math.ceil(r1 * fy), src.height)
                strip = np.asarray(arr[s0:s1])[..., :3]
                out[r0:r1] = cv2.resize(strip, (out_w, r1 - r0), interpolation=interp)
        store.close()
    return out, base_mpp, out_w / w0
