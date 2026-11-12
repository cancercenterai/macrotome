import json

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


def test_segformer_predict_tiles_match_one_pass_shape():
    torch = __import__("pytest").importorskip("torch")
    smp = __import__("pytest").importorskip("segmentation_models_pytorch")
    from macrotome.models import segformer

    torch.manual_seed(0)
    net = smp.create_model("segformer", encoder_name="mit_b0", encoder_weights=None, classes=3).eval()
    img = np.full((96, 160, 3), 230, np.uint8)
    p_one = segformer.predict(net, img, tile=256)
    p_tiled = segformer.predict(net, img, tile=64, overlap=16)
    assert p_one.shape == p_tiled.shape == (3, 96, 160)
    assert p_tiled.min() >= 0 and p_tiled.max() <= 1
