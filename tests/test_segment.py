import json

import cv2
import numpy as np
import tifffile
from shapely.geometry import shape

from macrotome.segment import PEN, QUALITY, TISSUE, Result, geojson, layers_from_probs, read_slide, write


def test_pen_wins_over_tissue_and_quality():
    p = np.zeros((3, 2, 3), np.float32)
    p[0] = [[0.9, 0.9, 0.1], [0.9, 0.1, 0.1]]  # tissue
    p[1] = [[0.9, 0.1, 0.1], [0.1, 0.1, 0.1]]  # pen
    p[2] = [[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]]  # quality
    lab = layers_from_probs(p)
    assert lab.tolist() == [[PEN, TISSUE | QUALITY, QUALITY], [TISSUE, 0, 0]]


def _result(labels: np.ndarray, base_mpp: float = 0.5) -> Result:
    probs = np.zeros((3, *labels.shape), np.float32)
    img = np.full((*labels.shape, 3), 240, np.uint8)
    return Result("slide.svs", "segformer", 8.0, base_mpp, labels, probs, {}, img)


def test_geojson_is_valid_and_in_level0_pixels():
    lab = np.zeros((60, 80), np.uint8)
    lab[10:50, 10:70] = TISSUE
    lab[20:30, 20:30] = 0  # a hole
    lab[5:8, 72:78] = PEN
    g = geojson(_result(lab))
    feats = {f["properties"]["classification"]["name"]: shape(f["geometry"]) for f in g["features"]}
    assert set(feats) == {"tissue", "pen"}
    assert all(geom.is_valid for geom in feats.values())
    scale = 8.0 / 0.5  # 16 level-0 px per output px
    # contours run through boundary pixel centres: half a pixel inside the edge
    assert abs(feats["tissue"].area / scale**2 - (40 * 60 - 100)) < 0.06 * 2300
    assert feats["tissue"].bounds[0] == 10.5 * scale


def test_write_outputs(tmp_path):
    lab = np.zeros((40, 40), np.uint8)
    lab[5:30, 5:30] = TISSUE
    lab[0:4, 0:40] |= QUALITY
    files = write(_result(lab), tmp_path)
    assert tifffile.imread(files["layers"]).tolist() == lab.tolist()
    summary = json.loads(files["summary"].read_text())
    assert summary["layers"]["tissue"]["area_mm2"] == round(25 * 25 * 0.008**2, 3)
    assert summary["layers"]["quality"]["pieces"] == 1
    assert files["overlay"].exists()


def test_read_slide_resamples_tiff_to_8um(tmp_path):
    img = np.full((800, 1200, 3), 255, np.uint8)
    img[200:600, 400:800] = (200, 60, 120)
    path = tmp_path / "s.tif"
    # 2 µm/px = 5000 px per cm
    tifffile.imwrite(path, img, photometric="rgb", resolution=(5000, 5000), resolutionunit="CENTIMETER")
    out, base = read_slide(path)
    assert base == 2.0
    assert out.shape == (200, 300, 3)
    assert tuple(out[100, 150]) == (200, 60, 120)


def _write_pyramid(path, img, mpp, levels=3):
    """Uncompressed tiled RGB pyramid with 2x sub-resolutions and resolution tags."""
    with tifffile.TiffWriter(path) as tif:
        for i in range(levels):
            if i:
                img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            px_per_cm = 1e4 / (mpp * 2**i)
            extra = {"subfiletype": 1} if i else {"subifds": levels - 1}
            tif.write(img, photometric="rgb", tile=(256, 256), resolution=(px_per_cm, px_per_cm),
                      resolutionunit="CENTIMETER", **extra)


def test_read_slide_reads_a_pyramid_whose_base_is_already_coarse(tmp_path):
    """Level 0 of a pyramid is the level to read when the slide is stored near the target resolution: opening
    that level used to give a group of all levels and failed with ``TypeError: path=slice(...)``."""
    img = np.random.default_rng(0).integers(0, 255, (1100, 1300, 3), dtype=np.uint8)
    path = tmp_path / "coarse.tif"
    _write_pyramid(path, img, 8.0)  # levels at 8, 16, 32 µm/px
    out, base = read_slide(path)
    assert base == 8.0
    assert np.array_equal(out, img)


def test_read_slide_enlarges_bilinearly(tmp_path):
    """A slide coarser than 8 µm/px is enlarged in one bilinear resize, the way the models saw such slides."""
    yy, xx = np.mgrid[0:900, 0:1000]
    img = np.stack([(yy * 7 + xx * 3) % 256, (xx * 5) % 256, (yy * 11) % 256], -1).astype(np.uint8)
    path = tmp_path / "ten.tif"
    _write_pyramid(path, img, 10.0)
    out, base = read_slide(path)
    assert base == 10.0
    assert out.shape == (1125, 1250, 3)
    assert np.array_equal(out, cv2.resize(img, (1250, 1125), interpolation=cv2.INTER_LINEAR))


def test_openslide_reads_large_levels_in_tiles(tmp_path, monkeypatch):
    """A level read in parallel tiles (a slide without a pyramid) gives the same image as one area resize."""
    __import__("pytest").importorskip("openslide")
    import macrotome.slide as slide

    yy, xx = np.mgrid[0:1600, 0:2400]
    img = np.stack([(yy // 3 + xx // 5) % 256, (xx // 4) % 256, (yy // 6) % 256], -1).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    path = tmp_path / "flat.tif"
    tifffile.imwrite(path, img, tile=(256, 256), photometric="rgb", compression="jpeg", compressionargs={"level": 95})
    monkeypatch.setattr(slide, "_OPENSLIDE_WHOLE_PX", 1000)
    monkeypatch.setattr(slide, "_READ_TILE", 500)
    out, base, scale = slide._read_openslide(path, 8.0, 0.5, "test")
    assert (base, out.shape) == (0.5, (100, 150, 3))
    whole = cv2.resize(tifffile.imread(path), (150, 100), interpolation=cv2.INTER_AREA)
    assert np.abs(out.astype(int) - whole).mean() < 0.5

def test_segformer_predict_tiles_match_one_pass_shape():
    torch = __import__("pytest").importorskip("torch")
    transformers = __import__("pytest").importorskip("transformers")
    from macrotome.models import segformer

    torch.manual_seed(0)
    cfg = transformers.SegformerConfig(hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2], num_labels=3)
    net = transformers.SegformerForSemanticSegmentation(cfg).eval()
    img = np.full((96, 160, 3), 230, np.uint8)
    p_one = segformer.predict(net, img, tile=256)
    p_tiled = segformer.predict(net, img, tile=64, overlap=16)
    assert p_one.shape == p_tiled.shape == (3, 96, 160)
    assert p_tiled.min() >= 0 and p_tiled.max() <= 1
